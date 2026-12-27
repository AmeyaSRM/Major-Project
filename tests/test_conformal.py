"""Coverage sanity check on synthetic predictions: calibrated methods should cover ~90%."""
import numpy as np
import pandas as pd
from expertsplit.conformal import calibrate, metrics, conformal_quantile, domain_weights


def synth(n, cam, rng, shift=0.0):
    true = rng.uniform(0.2, 0.8, n)
    dis = rng.gamma(2, 0.03, n)                       # expert disagreement
    ys = true[:, None] + dis[:, None] * rng.normal(size=(n, 5))
    heads = true[:, None] + shift + 0.8 * dis[:, None] * rng.normal(size=(n, 5)) + 0.02 * rng.normal(size=(n, 1))
    df = pd.DataFrame({f"pred_e{e+1}": heads[:, e] for e in range(5)})
    for e in range(5):
        df[f"y_e{e+1}"] = ys[:, e]
    df["y_min"], df["y_max"] = ys.min(1), ys.max(1)
    df["camera"], df["patient_id"] = cam, [f"{cam}{i}" for i in range(n)]
    df["m_lo"] = df["m_hi"] = 0.0
    return df


def test_coverage():
    rng = np.random.default_rng(1)
    cal, test = synth(2000, "A", rng), synth(4000, "A", rng)
    for m in ("range_abs", "range_scaled"):
        lo, hi = calibrate(cal, test, m, 0.1)
        r = metrics(test, lo, hi, n_boot=50)
        assert 0.88 <= r["coverage"] <= 0.92, (m, r["coverage"])
    lo, hi = calibrate(cal, test, "raw_heads", 0.1, mode="none")
    assert metrics(test, lo, hi, n_boot=10)["coverage"] < 0.85


def test_quantile_edge():
    assert conformal_quantile([0.1] * 5, 0.1) == float("inf")   # n too small for 90%
    assert conformal_quantile(np.arange(99), 0.1) == 89


def test_shift_and_weighted():
    rng = np.random.default_rng(2)
    cal = synth(1500, "src", rng)
    tgt = synth(1500, "tgt", rng, shift=0.05)
    lo, hi = calibrate(cal, tgt, "range_scaled", 0.1)
    g = metrics(tgt, lo, hi, n_boot=10)["coverage"]
    # mondrian with 300 labelled target images restores coverage
    lab, rest = tgt.iloc[:300], tgt.iloc[300:]
    lo, hi = calibrate(pd.concat([cal, lab]), rest, "range_scaled", 0.1, mode="mondrian")
    mo = metrics(rest, lo, hi, n_boot=10)["coverage"]
    assert mo > g and mo >= 0.87, (g, mo)
    f_cal = rng.normal(size=(len(cal), 8))
    f_t = rng.normal(size=(len(tgt), 8)) + 0.5
    wc, wt = domain_weights(f_cal, f_t)
    lo, hi = calibrate(cal, tgt, "range_scaled", 0.1, mode="weighted", w_cal=wc, w_test=wt)
    assert np.isfinite(lo).all()


if __name__ == "__main__":
    test_coverage(); test_quantile_edge(); test_shift_and_weighted(); print("conformal tests passed")


def test_impossible_expert_cdr_left_out():
    """An expert CDR above 1 (cup mask taller than disc mask) must not set the reference range."""
    import pandas as pd
    from expertsplit.conformal import clean_reference
    df = pd.DataFrame({"y_e1": [0.5, 2.4], "y_e2": [0.6, 0.55], "y_e3": [0.4, 0.6],
                       "y_e4": [0.5, 0.5], "y_e5": [0.45, 1.7], "y_min": [0.4, 0.5], "y_max": [0.6, 2.4]})
    out, n = clean_reference(df)
    assert n == 2
    assert list(out.y_max.round(2)) == [0.6, 0.6] and list(out.y_min.round(2)) == [0.4, 0.5]
