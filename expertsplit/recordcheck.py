"""RecordCheck: does this visual field plausibly belong with this fundus photo?

From the photo we predict a 90% range for the eye's visual-field mean sensitivity (dB), with
conformalised quantile regression on patient-separated GRAPE data. A recorded field outside
the range gets a small conformal p-value, flagged as a possible wrong-patient / wrong-eye
pairing. Across a batch, Benjamini-Hochberg keeps the false-alarm share controlled.

    python -m expertsplit.recordcheck --preds runs/D_official/preds_grape.csv --data data \
        --calibration runs/D_official/calibration.json --out runs/recordcheck
    # ablation without the CDR-interval width feature:
    python -m expertsplit.recordcheck ... --no-width --out runs/recordcheck_nowidth

Synthetic swaps are a proxy for real misfilings; say so when reporting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from .data import patient_split


def feature_table(preds: pd.DataFrame, cal: dict | None, use_width: bool = True) -> pd.DataFrame:
    h = preds[[f"pred_e{e}" for e in range(1, 6)]].to_numpy(float)
    lo, hi = np.nanmin(h, 1), np.nanmax(h, 1)
    if "m_lo" in preds:
        lo, hi = lo - preds.m_lo.fillna(0).to_numpy(), hi + preds.m_hi.fillna(0).to_numpy()
    spread = np.nanmax(h, 1) - np.nanmin(h, 1)
    if cal:
        w = cal["q_global"] * (spread + cal["delta"])
        lo, hi = np.clip(lo - w, 0, 1), np.clip(hi + w, 0, 1)
    f = pd.DataFrame({"cdr_mean": np.nanmean(h, 1), "cdr_lo": lo, "cdr_hi": hi}, index=preds.index)
    if use_width:
        f["cdr_width"] = hi - lo
    return f


class RecordCheckModel:
    def __init__(self, alpha=0.1, use_width=True, seed=0):
        self.alpha, self.use_width, self.seed = alpha, use_width, seed

    def _gbr(self, q):
        return GradientBoostingRegressor(loss="quantile", alpha=q, n_estimators=300, max_depth=3,
                                         learning_rate=0.03, subsample=0.8, random_state=self.seed)

    def fit(self, X_tr, y_tr, X_cal, y_cal):
        self.cols = list(X_tr.columns)
        self.lo_m = self._gbr(self.alpha / 2).fit(X_tr, y_tr)
        self.hi_m = self._gbr(1 - self.alpha / 2).fit(X_tr, y_tr)
        self.med_m = self._gbr(0.5).fit(X_tr, y_tr)
        lo, hi = self.lo_m.predict(X_cal), self.hi_m.predict(X_cal)
        self.cal_scores = np.sort(np.maximum(lo - y_cal, y_cal - hi))
        n = len(self.cal_scores)
        k = int(np.ceil((n + 1) * (1 - self.alpha)))
        self.q = self.cal_scores[min(k, n) - 1]
        res = np.abs(y_cal - self.med_m.predict(X_cal))
        self.fixed_cut = float(np.quantile(res, 0.95))     # baseline: residual cut at 95th percentile
        return self

    def interval(self, X):
        return self.lo_m.predict(X[self.cols]) - self.q, self.hi_m.predict(X[self.cols]) + self.q

    def pvalue(self, X, y):
        s = np.maximum(self.lo_m.predict(X[self.cols]) - y, y - self.hi_m.predict(X[self.cols]))
        n = len(self.cal_scores)
        return (1 + n - np.searchsorted(self.cal_scores, s, side="left")) / (n + 1)

    def baseline_flag(self, X, y):
        return np.abs(y - self.med_m.predict(X[self.cols])) > self.fixed_cut

    def check(self, head_cdr, interval, age, ms, level=0.05):
        """Single photo + recorded field, as used by the app."""
        h = np.asarray(head_cdr, float)
        lo, hi = interval
        row = {"cdr_mean": np.nanmean(h), "cdr_lo": lo, "cdr_hi": hi, "cdr_width": hi - lo, "age": age}
        X = pd.DataFrame([row])
        a, b = self.interval(X)
        p = float(self.pvalue(X, np.array([ms]))[0])
        return {"lo": float(a[0]), "hi": float(b[0]), "p": p, "flag": p < level}

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


def bh(p, q=0.05):
    p = np.asarray(p)
    order = np.argsort(p)
    thr = q * np.arange(1, len(p) + 1) / len(p)
    ok = p[order] <= thr
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    flag = np.zeros(len(p), bool)
    flag[order[:k]] = True
    return flag


def make_swaps(test: pd.DataFrame, rng) -> pd.DataFrame:
    """Correct pairs plus wrong-patient, wrong-eye and severity-matched swaps (VF moved, photo kept)."""
    rows = []
    by_pat = {p: g for p, g in test.groupby("patient_id")}
    pats = list(by_pat)
    for i, r in test.iterrows():
        rows.append({"photo": i, "vf_ms": r.vf_ms, "kind": "correct", "gap": 0.0})
        others = test[test.patient_id != r.patient_id]
        if len(others):
            o = others.iloc[rng.integers(len(others))]
            rows.append({"photo": i, "vf_ms": o.vf_ms, "kind": "wrong_patient", "gap": abs(o.vf_ms - r.vf_ms)})
            close = others[(others.vf_ms - r.vf_ms).abs() < 2]
            if len(close):
                o = close.iloc[rng.integers(len(close))]
                rows.append({"photo": i, "vf_ms": o.vf_ms, "kind": "severity_matched", "gap": abs(o.vf_ms - r.vf_ms)})
        g = by_pat[r.patient_id]
        fellow = g[g.eye != r.eye]
        if len(fellow):
            same = fellow[fellow.visit == r.visit] if "visit" in fellow else fellow
            o = (same if len(same) else fellow).iloc[0]
            rows.append({"photo": i, "vf_ms": o.vf_ms, "kind": "wrong_eye", "gap": abs(o.vf_ms - r.vf_ms)})
    del pats
    return pd.DataFrame(rows)


def evaluate(model, test, Xte, level=0.05, seed=0):
    rng = np.random.default_rng(seed)
    pairs = make_swaps(test, rng)
    X = Xte.loc[pairs.photo].reset_index(drop=True)
    y = pairs.vf_ms.to_numpy(float)
    pairs["p"] = model.pvalue(X, y)
    pairs["flag"] = pairs.p < level
    pairs["baseline_flag"] = model.baseline_flag(X, y)
    out = {"n_test_photos": int(len(test)), "n_test_patients": int(test.patient_id.nunique()), "level": level}
    for k, g in pairs.groupby("kind"):
        out[f"flag_rate_{k}"] = float(g.flag.mean())
        out[f"baseline_flag_rate_{k}"] = float(g.baseline_flag.mean())
        out[f"n_{k}"] = int(len(g))
    sw = pairs[pairs.kind != "correct"]
    bins = [0, 2, 5, 10, 100]
    sw = sw.assign(gap_bin=pd.cut(sw.gap, bins, right=False).astype(str))
    out["detection_by_gap_dB"] = sw.groupby("gap_bin").flag.mean().round(3).to_dict()
    # batch: correct pairs + 10% wrong-patient swaps, Benjamini-Hochberg at 5%
    cor = pairs[pairs.kind == "correct"]
    wp = pairs[pairs.kind == "wrong_patient"].sample(frac=1, random_state=seed).head(max(1, len(cor) // 10))
    batch = pd.concat([cor, wp])
    f = bh(batch.p.to_numpy(), level)
    is_swap = (batch.kind != "correct").to_numpy()
    out["bh_false_discovery_share"] = float((f & ~is_swap).sum() / max(1, f.sum()))
    out["bh_swaps_found"] = float((f & is_swap).sum() / max(1, is_swap.sum()))
    return out, pairs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True, help="predict.py output on manifest_grape.csv")
    ap.add_argument("--data", default="data")
    ap.add_argument("--calibration")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--level", type=float, default=0.05)
    ap.add_argument("--no-width", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    preds = pd.read_csv(a.preds)
    man = pd.read_csv(Path(a.data) / "manifest_grape.csv")
    df = preds.merge(man[["uid", "vf_ms", "age", "eye", "visit"]], on="uid", how="inner")
    df = df[np.isfinite(df.vf_ms)].reset_index(drop=True)
    cal = json.load(open(a.calibration)) if a.calibration else None
    X = feature_table(df, cal, not a.no_width)
    X["age"] = pd.to_numeric(df.age, errors="coerce").fillna(df.age.median() if df.age.notna().any() else 60)
    tr, ca, te = patient_split(df, (0.5, 0.25, 0.25), a.seed)
    m = RecordCheckModel(a.alpha, not a.no_width, a.seed).fit(X.loc[tr.index], tr.vf_ms, X.loc[ca.index], ca.vf_ms.to_numpy())
    lo, hi = m.interval(X.loc[te.index])
    cov = float(np.mean((te.vf_ms >= lo) & (te.vf_ms <= hi)))
    res, pairs = evaluate(m, te, X.loc[te.index], a.level, a.seed)
    res.update(vf_interval_coverage=cov, vf_interval_mean_width_dB=float(np.mean(hi - lo)),
               features=m.cols, n_patients_train=int(tr.patient_id.nunique()), n_patients_calib=int(ca.patient_id.nunique()))
    json.dump(res, open(out / "results.json", "w"), indent=2)
    pairs.to_csv(out / "pairs.csv", index=False)
    m.save(out / "model.joblib")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
