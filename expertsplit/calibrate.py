"""Calibrate and score every interval method on a predictions file.

    python -m expertsplit.calibrate --preds runs/D_official/preds.csv --alpha 0.1
    python -m expertsplit.calibrate --preds runs/D_loco_Forus/preds.csv --modes global mondrian weighted --target-labelled 20

--target-labelled N moves N patients of the test camera into calibration (only for
'mondrian'); they are removed from the test set for every mode so results compare.
Writes <preds>.conformal.csv and prints a table.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .conformal import MAX_CDR, available_methods, calibrate, clean_reference, domain_weights, metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--calib-role", default="calib")
    ap.add_argument("--test-role", default="test")
    ap.add_argument("--modes", nargs="*", default=["none", "global"])
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--target-labelled", type=int, default=0)
    ap.add_argument("--trim", action="store_true", help="use 2nd-lowest/2nd-highest expert as the range (outlier check)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-preds", help="score on this predictions file instead (e.g. PAPILA), calibrating on --preds")
    ap.add_argument("--export", help="write the main method's calibration (for the demo app) to this JSON")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.preds)
    need_feats = any(m == "weighted" for m in a.modes)
    feats = np.load(a.preds + ".feat.npy") if need_feats else None
    if a.test_preds:
        ext = pd.read_csv(a.test_preds).assign(role="external_test")
        if "camera" in ext:
            ext["camera"] = ext.camera.astype(str)
        df = pd.concat([df, ext], ignore_index=True)
        a.test_role = "external_test"
        if need_feats:
            feats = np.vstack([feats, np.load(a.test_preds + ".feat.npy")])
    df, n_bad = clean_reference(df)
    if n_bad:
        print(f"left out {n_bad} expert CDRs above {MAX_CDR} (cup mask taller than disc mask)")
    if a.trim:
        y = df[[f"y_e{e}" for e in range(1, 6)]].to_numpy(float)
        ys = np.sort(y, 1)
        n = np.isfinite(y).sum(1)
        df["y_min"] = np.where(n >= 4, ys[:, 1], ys[:, 0])
        df["y_max"] = np.array([r[np.isfinite(r)][-2] if k >= 4 else r[np.isfinite(r)][-1] if k else np.nan
                                for r, k in zip(ys, n)])
    cal = df[df.role == a.calib_role]
    test = df[df.role == a.test_role]
    cal = cal[np.isfinite(cal.y_min) & np.isfinite(cal.y_max)]
    test = test[np.isfinite(test.y_min) & np.isfinite(test.y_max)]
    if a.target_labelled:
        rng = np.random.default_rng(a.seed)
        pats = rng.permutation(np.array(sorted(test.patient_id.unique()), dtype=object))[: a.target_labelled]
        moved = test[test.patient_id.isin(set(pats))]
        test = test[~test.patient_id.isin(set(pats))]
        cal_m = pd.concat([cal, moved])
    else:
        cal_m = cal
    print(f"calibration {len(cal)} images, test {len(test)} images, cameras test {sorted(test.camera.unique())}")
    rows = []
    for method in a.methods or available_methods(df):
        for mode in a.modes:
            kw = {}
            c = cal_m if mode == "mondrian" else cal
            if mode == "weighted":
                kw["w_cal"], kw["w_test"] = domain_weights(feats[c.index.to_numpy()], feats[test.index.to_numpy()])
            if method == "consensus" and mode == "none":
                continue
            lo, hi = calibrate(c, test, method, a.alpha, mode, **kw)
            m = metrics(test, lo, hi, a.n_boot, a.seed)
            rows.append({"method": method, "mode": mode, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in m.items()}})
    res = pd.DataFrame(rows)
    res["reference"] = "cleaned"          # impossible expert CDRs left out (see conformal.clean_reference)
    base = a.test_preds or a.preds
    out = base.replace(".csv", "") + (".trim" if a.trim else "") + ".conformal.csv"
    res.to_csv(out, index=False)
    cols = [c for c in ["method", "mode", "n", "coverage", "coverage_ci", "width", "coverage_high_disagreement", "borderline_rate"] if c in res]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if np.isinf(res.width.astype(float)).any():
        print("note: some widths are infinite because the calibration set is too small for this alpha "
              f"(need at least {int(np.ceil(1 / a.alpha)) - 1} images per group).")
    print("->", out)
    if a.export:
        export_calibration(cal, a.alpha, a.export, n_bad)


def export_calibration(cal, alpha, path, n_bad=0):
    """Save q for range_scaled (global and per camera) so the app can widen bands without the data."""
    from .conformal import base_band, range_scores, conformal_quantile
    lo, hi, sc = base_band(cal, "range_scaled")
    s = range_scores(lo, hi, sc, cal.y_min.to_numpy(float), cal.y_max.to_numpy(float), 0.02)
    d = {"method": "range_scaled", "alpha": alpha, "delta": 0.02, "n_calib": int(len(cal)),
         "q_global": conformal_quantile(s, alpha),
         "q_camera": {c: conformal_quantile(s[(cal.camera == c).to_numpy()], alpha) for c in sorted(cal.camera.unique())},
         "n_camera": {c: int((cal.camera == c).sum()) for c in sorted(cal.camera.unique())},
         "reference": "cleaned", "expert_cdrs_left_out": n_bad}
    json.dump(d, open(path, "w"), indent=2)
    print("calibration ->", path, d)


if __name__ == "__main__":
    main()
