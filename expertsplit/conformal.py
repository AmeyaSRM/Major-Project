"""Split-conformal intervals that target the five-expert CDR range.

Notation per image: heads' CDRs h_1..h_5, band [lo, hi] = [min h - m_lo, max h + m_hi]
(m = 0 without a margin head), head spread s = max h - min h, expert range [y_min, y_max].

Nonconformity score (range target):
    r = max(lo - y_min, y_max - hi)                  (how far the range sticks out)
    scaled: r / (s + delta)                           (disagreement-scaled, the paper's main method)
With q the ceil((n+1)(1-alpha))-th smallest calibration score, the interval
    [lo - q (s+delta), hi + q (s+delta)]
contains the whole expert range with probability >= 1 - alpha for exchangeable data.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def conformal_quantile(scores, alpha: float) -> float:
    s = np.sort(np.asarray(scores, float)[np.isfinite(scores)])
    n = len(s)
    if n == 0:
        return float("inf")
    k = math.ceil((n + 1) * (1 - alpha))
    return float(s[k - 1]) if k <= n else float("inf")


def weighted_quantile(scores, w_cal, w_test, alpha: float) -> np.ndarray:
    """Tibshirani et al. (2019) weighted split conformal: one quantile per test point."""
    s = np.asarray(scores, float)
    order = np.argsort(s)
    s, w_cal = s[order], np.asarray(w_cal, float)[order]
    out = np.empty(len(w_test))
    cw = np.cumsum(w_cal)
    for i, wt in enumerate(w_test):
        p = cw / (cw[-1] + wt)
        k = np.searchsorted(p, 1 - alpha)
        out[i] = s[k] if k < len(s) else np.inf
    return out


# A vertical CDR above 1 means the expert's cup mask is taller than their disc mask, which can't be
# right (usually a cup mask saved inverted). Such values are left out of the reference range.
MAX_CDR = 1.0


def clean_reference(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Leave out impossible expert CDRs (> MAX_CDR) and recompute each photo's expert range."""
    cols = [f"y_e{e}" for e in range(1, 6) if f"y_e{e}" in df]
    if not cols:
        return df, 0
    df = df.copy()
    y = np.array(df[cols].to_numpy(float))
    bad = y > MAX_CDR
    y[bad] = np.nan
    df[cols] = y
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            df["y_min"], df["y_max"] = np.nanmin(y, 1), np.nanmax(y, 1)
    return df, int(bad.sum())


def heads(df: pd.DataFrame, prefix="pred_e") -> np.ndarray:
    return df[[f"{prefix}{e}" for e in range(1, 6)]].to_numpy(float)


def base_band(df: pd.DataFrame, method: str):
    """Return (lo, hi, scale) before calibration for each method."""
    h = heads(df)
    hmin, hmax = np.nanmin(h, 1), np.nanmax(h, 1)
    spread = hmax - hmin
    mean = np.nanmean(h, 1)
    m_lo = df.get("m_lo", pd.Series(0.0, index=df.index)).fillna(0).to_numpy(float)
    m_hi = df.get("m_hi", pd.Series(0.0, index=df.index)).fillna(0).to_numpy(float)
    one = np.ones(len(df))
    if method == "consensus":
        return mean, mean, one
    if method == "raw_heads":
        return hmin, hmax, one
    if method == "range_abs":
        return hmin - m_lo, hmax + m_hi, one
    if method == "range_scaled":
        return hmin - m_lo, hmax + m_hi, spread
    if method == "cqr":
        return df.q_lo.to_numpy(float), df.q_hi.to_numpy(float), one
    if method == "cqr_scaled":
        return df.q_lo.to_numpy(float), df.q_hi.to_numpy(float), spread
    if method == "ensemble":
        return df.ens_lo.to_numpy(float), df.ens_hi.to_numpy(float), one
    raise ValueError(method)


def range_scores(lo, hi, scale, y_min, y_max, delta):
    return np.maximum(lo - y_min, y_max - hi) / (scale + delta)


def available_methods(df: pd.DataFrame):
    ms = ["consensus", "raw_heads", "range_abs", "range_scaled"]
    if "q_lo" in df and df.q_lo.notna().any():
        ms += ["cqr", "cqr_scaled"]
    if "ens_lo" in df and df.ens_lo.notna().any():
        ms += ["ensemble"]
    return ms


def calibrate(cal: pd.DataFrame, test: pd.DataFrame, method: str, alpha: float = 0.1,
              mode: str = "global", w_cal=None, w_test=None, delta: float | None = None):
    """Return (lo, hi) intervals on `test`.

    mode: global | mondrian (per-camera quantile, needs labelled calibration images of the
    test camera in `cal`) | weighted (needs density-ratio weights) | none (no calibration).
    """
    lo_c, hi_c, sc_c = base_band(cal, method)
    lo_t, hi_t, sc_t = base_band(test, method)
    if delta is None:
        delta = 0.02 if method.endswith("scaled") else 0.0
    if mode == "none":
        return lo_t, hi_t
    s = range_scores(lo_c, hi_c, sc_c, cal.y_min.to_numpy(float), cal.y_max.to_numpy(float), delta)
    if mode == "global":
        q = np.full(len(test), conformal_quantile(s, alpha))
    elif mode == "mondrian":
        q = np.empty(len(test))
        for cam in test.camera.unique():
            idx = (test.camera == cam).to_numpy()
            sc = s[(cal.camera == cam).to_numpy()]
            q[idx] = conformal_quantile(sc, alpha) if len(sc) else conformal_quantile(s, alpha)
    elif mode == "weighted":
        q = weighted_quantile(s, w_cal, w_test, alpha)
    else:
        raise ValueError(mode)
    width = q * (sc_t + delta)
    return lo_t - width, hi_t + width


def domain_weights(f_cal: np.ndarray, f_test: np.ndarray, n_comp: int = 16, clip: float = 20.0):
    """Density-ratio weights w(x) = p(test|x)/p(cal|x) from a logistic 'which camera set' classifier."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([f_cal, f_test])
    y = np.r_[np.zeros(len(f_cal)), np.ones(len(f_test))]
    Z = StandardScaler().fit_transform(X)
    Z = PCA(n_components=min(n_comp, Z.shape[1], len(Z) - 1)).fit_transform(Z)
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(Z, y)
    p = clf.predict_proba(Z)[:, 1].clip(1e-4, 1 - 1e-4)
    w = (p / (1 - p)) * (len(f_cal) / len(f_test))
    w = np.clip(w, 1 / clip, clip)
    return w[: len(f_cal)], w[len(f_cal):]


def metrics(test: pd.DataFrame, lo, hi, n_boot: int = 1000, seed: int = 0, refer_t: float = 0.6) -> dict:
    y_min, y_max = test.y_min.to_numpy(float), test.y_max.to_numpy(float)
    ok = np.isfinite(y_min) & np.isfinite(y_max)
    cov = ((lo <= y_min) & (hi >= y_max)).astype(float)
    width = np.clip(hi - lo, 0, None)
    disagree = y_max - y_min
    # a photo where no disc was found has no interval (NaN). It counts as a miss for coverage, and
    # widths are averaged over the photos that do have an interval; the count is reported.
    has = ~np.isnan(width)
    res = {"n": int(ok.sum()), "coverage": float(np.mean(cov[ok])),
           "width": float(np.mean(width[ok & has])) if (ok & has).any() else float("nan"),
           "median_width": float(np.median(width[ok & has])) if (ok & has).any() else float("nan"),
           "no_interval": int((ok & ~has).sum())}
    # coverage by disagreement tercile
    if ok.sum() >= 6:
        t1, t2 = np.quantile(disagree[ok], [1 / 3, 2 / 3])
        for name, m in (("low", disagree <= t1), ("mid", (disagree > t1) & (disagree <= t2)), ("high", disagree > t2)):
            mm = m & ok
            res[f"coverage_{name}_disagreement"] = float(np.mean(cov[mm])) if mm.any() else float("nan")
    # bootstrap by patient
    rng = np.random.default_rng(seed)
    pats = test.patient_id.to_numpy()
    up = np.unique(pats[ok])
    idx_by = {p: np.where((pats == p) & ok)[0] for p in up}
    covs, wids = [], []
    for _ in range(n_boot):
        pick = rng.choice(up, len(up), replace=True)
        ii = np.concatenate([idx_by[p] for p in pick])
        covs.append(cov[ii].mean())
        wids.append(np.nanmean(width[ii]))
    res["coverage_ci"] = [float(np.quantile(covs, 0.025)), float(np.quantile(covs, 0.975))]
    res["width_ci"] = [float(np.quantile(wids, 0.025)), float(np.quantile(wids, 0.975))]
    # referral: refer if the whole interval is above t, no referral if below, else borderline (review)
    refer = lo > refer_t
    clear = hi < refer_t
    border = ~(refer | clear)
    res["borderline_rate"] = float(border[ok].mean())
    if "decision_majority" in test:
        pos = test.decision_majority.fillna("").str.upper().str.contains("GLAUCOMA").to_numpy()
        auto = (refer | clear) & ok
        if auto.any():
            res["auto_decision_accuracy_vs_majority"] = float(np.mean(refer[auto] == pos[auto]))
    return res
