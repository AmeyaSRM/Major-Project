"""Leave-one-camera-out: train on two Chaksu cameras, calibrate on held-out images of those two,
test on the third. Runs train -> predict -> calibrate for each camera in turn.

    python -m expertsplit.run_loco --data data --variant D --epochs 60 --amp --pretrained --out runs/loco_D

Writes runs/loco_D/<Camera>/{best.pt, preds.csv, preds.conformal.csv} and a summary
runs/loco_D/summary.csv (one row per camera x method x calibration mode).
Re-running skips steps whose output already exists, so an interrupted run resumes.
Each camera can also be run on its own (--cameras Remidio), e.g. in a separate Colab session.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import calibrate, predict, train

CAMERAS = ["Bosch", "Forus", "Remidio"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--variant", default="D")
    ap.add_argument("--cameras", nargs="*", default=CAMERAS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--target-labelled", type=int, default=20, help="target-camera patients used by Mondrian recalibration")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--centre", default="gt", choices=["gt", "pred"], help="crop test photos on the expert disc or the locator's")
    a, rest = ap.parse_known_args(argv)   # anything else goes straight to train.py (epochs, bs, amp, ...)
    out = Path(a.out)
    for cam in a.cameras:
        d = out / cam
        if not (d / "done.txt").exists():
            train.main(["--data", a.data, "--fold", f"loco:{cam}", "--variant", a.variant, "--resume",
                        "--workers", str(a.workers), "--out", str(d)] + rest)
        preds = d / "preds.csv"
        if not preds.exists():
            predict.main(["--ckpt", str(d / "best.pt"), "--data", a.data, "--workers", str(a.workers),
                          "--tta", "--centre", a.centre, "--out", str(preds)])
        if not (d / "preds.conformal.csv").exists():
            calibrate.main(["--preds", str(preds), "--alpha", str(a.alpha), "--modes", "none", "global",
                            "mondrian", "weighted", "--target-labelled", str(a.target_labelled)])
        else:
            print(f"{cam}: already finished, results loaded from {d}")
    s = collect(out)
    if s is not None:
        print(s[["held_out_camera", "method", "mode", "n", "coverage", "width"]].to_string(index=False))


def collect(out) -> pd.DataFrame | None:
    """Rebuild <out>/summary.csv from every camera folder that is finished, so cameras run in
    separate sessions (or separate notebooks) still end up in one table."""
    out = Path(out)
    summ = []
    for cam in CAMERAS:
        f = out / cam / "preds.conformal.csv"
        if f.exists():
            r = pd.read_csv(f)
            r.insert(0, "held_out_camera", cam)
            summ.append(r)
    if not summ:
        return None
    s = pd.concat(summ)
    s.to_csv(out / "summary.csv", index=False)
    return s


if __name__ == "__main__":
    main()
