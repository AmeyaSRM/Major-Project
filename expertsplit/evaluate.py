"""Segmentation and CDR accuracy of a trained model on one split.

    python -m expertsplit.evaluate --ckpt runs/D_official/best.pt --data data --role test --out runs/D_official/eval_test.json

Reports, per expert head against that expert's own masks:
  Dice for disc and cup, and mean absolute CDR error;
plus the mean-head CDR against the mean expert CDR, and how well the spread of the five head
CDRs tracks the real spread of the five experts (Spearman rank correlation). Masks are compared
on the 512-px crop centred on the experts' disc; CDR errors use the full-resolution expert CDRs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from .cdr import hard_vcdr
from .conformal import MAX_CDR
from .data import DiscCropDataset, load_manifests
from .predict import load
from .train import CHAKSU


def dice(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    inter = (a * b).sum(dim=(-1, -2))
    return (2 * inter + 1e-6) / (a.sum(dim=(-1, -2)) + b.sum(dim=(-1, -2)) + 1e-6)


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--role", default="test", help="split role from the run folder, or 'all' for every row")
    ap.add_argument("--manifests", nargs="*", default=None)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    model, cfg = load(a.ckpt, device)
    df = load_manifests(a.data, a.manifests or CHAKSU)
    df = df[df.n_experts > 0]
    if a.role != "all":
        f = Path(a.ckpt).parent / f"split_{a.role}.csv"
        df = df[df.uid.isin(set(pd.read_csv(f).uid))]
    df = df.reset_index(drop=True)
    dl = DataLoader(DiscCropDataset(df, a.data, cfg["size"], cfg["crop_frac"]), batch_size=a.bs, num_workers=a.workers)
    D = {"disc": [], "cup": []}
    V, P = [], []
    for b in dl:
        o = model(b["image"].to(device))
        y = b["labels"].to(device)
        md, mc = (o["p_disc"] > 0.5).float(), (o["p_cup"] > 0.5).float()
        D["disc"].append(dice(md, y[:, :, 0]).cpu())
        D["cup"].append(dice(mc, y[:, :, 1]).cpu())
        V.append(b["valid"])
        P.append(hard_vcdr(md, mc).cpu())
    valid = torch.cat(V).numpy() > 0
    pred = torch.cat(P).numpy()
    y = np.array(df[[f"cdr_e{e}" for e in range(1, 6)]].to_numpy(float))
    # an expert CDR above 1 means that expert's cup mask is taller than their disc mask (a broken
    # annotation), so that expert is left out for that photo, for Dice as well as CDR
    bad = y > MAX_CDR
    y[bad] = np.nan
    valid &= ~bad
    res = {"n_images": int(len(df)), "role": a.role, "reference": "cleaned",
           "expert_annotations_left_out": int(bad.sum()), "per_expert": {}}
    for e in range(5):
        ok = valid[:, e] & np.isfinite(y[:, e]) & np.isfinite(pred[:, e])
        res["per_expert"][f"expert_{e+1}"] = {
            "n": int(ok.sum()),
            "dice_disc": float(torch.cat(D["disc"]).numpy()[:, e][valid[:, e]].mean()) if valid[:, e].any() else None,
            "dice_cup": float(torch.cat(D["cup"]).numpy()[:, e][valid[:, e]].mean()) if valid[:, e].any() else None,
            "cdr_mae": float(np.abs(pred[ok, e] - y[ok, e]).mean()) if ok.any() else None}
    mh, me = np.nanmean(pred, 1), np.nanmean(y, 1)
    ok = np.isfinite(mh) & np.isfinite(me)
    res["mean_head_vs_mean_expert_cdr_mae"] = float(np.abs(mh[ok] - me[ok]).mean())
    hs, es = np.nanmax(pred, 1) - np.nanmin(pred, 1), np.nanmax(y, 1) - np.nanmin(y, 1)
    ok = np.isfinite(hs) & np.isfinite(es)
    if ok.sum() > 3:
        rho, p = spearmanr(hs[ok], es[ok])
        res["head_spread_vs_expert_spread_spearman"] = {"rho": float(rho), "p": float(p)}
    res["mean_dice_disc"] = float(np.nanmean([v["dice_disc"] for v in res["per_expert"].values() if v["dice_disc"] is not None]))
    res["mean_dice_cup"] = float(np.nanmean([v["dice_cup"] for v in res["per_expert"].values() if v["dice_cup"] is not None]))
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
