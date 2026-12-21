"""Run a trained model and write one row per image with every head's CDR.

    python -m expertsplit.predict --ckpt runs/D_official/best.pt --data data --out runs/D_official/preds.csv
        [--manifests manifest_papila.csv] [--tta] [--mc 20] [--extra-ckpt runs/D_seed1/best.pt ...]

Roles come from the run's split_*.csv files (train/val/calib/test); images from other
manifests (PAPILA, GRAPE) get role 'external'. Columns:
  pred_e1..e5      per-head vertical CDR from thresholded masks (hard, what we report)
  soft_e1..e5      the differentiable CDR used in training
  m_lo, m_hi       margin head (0 if absent);  q_lo, q_hi quantile head (NaN if absent)
  ens_lo, ens_hi   ensemble / MC-dropout spread of the mean-head CDR (when requested)
  y_e1..e5, y_min, y_max  ground-truth expert CDRs from the manifest (full-resolution masks)
Pooled 512-d encoder features go to <out>.feat.npy (used for weighted conformal and RecordCheck).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .cdr import hard_vcdr
from .data import DiscCropDataset, load_manifests
from .model import build_model
from .train import CHAKSU


def load(ckpt, device):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    c = ck["cfg"]
    m = build_model(c["variant"], encoder=c["encoder"], pretrained=False, head_type=c["head_type"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), c


@torch.no_grad()
def infer(model, x, tta=False, mc=False):
    o = model(x, mc_dropout=mc)
    pd_, pc = o["p_disc"], o["p_cup"]
    if tta:
        o2 = model(torch.flip(x, dims=[-1]), mc_dropout=mc)
        pd_ = (pd_ + torch.flip(o2["p_disc"], dims=[-1])) / 2
        pc = (pc + torch.flip(o2["p_cup"], dims=[-1])) / 2
    hard = hard_vcdr((pd_ > 0.5).float(), (pc > 0.5).float())
    return hard, o


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--extra-ckpt", nargs="*", default=[], help="more checkpoints for a deep ensemble")
    ap.add_argument("--data", default="data")
    ap.add_argument("--manifests", nargs="*", default=None, help="default: Chaksu train+test")
    ap.add_argument("--centre", default="gt", choices=["gt", "pred"], help="crop on GT disc centre or locator output")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--mc", type=int, default=0, help="MC-dropout samples (0 = off)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    model, cfg = load(a.ckpt, device)
    extras = [load(p, device)[0] for p in a.extra_ckpt]
    run_dir = Path(a.ckpt).parent
    df = load_manifests(a.data, a.manifests or CHAKSU)
    roles = {}
    for f in run_dir.glob("split_*.csv"):
        for u, r in pd.read_csv(f).values:
            roles[u] = r
    df["role"] = df.uid.map(roles).fillna("external")
    df = df[df.img_path.fillna("") != ""].reset_index(drop=True)
    centre = ("pred_cx", "pred_cy") if a.centre == "pred" else ("disc_cx", "disc_cy")
    ds = DiscCropDataset(df, a.data, cfg["size"], cfg["crop_frac"], train=False, centre_col=centre, with_labels=False)
    dl = DataLoader(ds, batch_size=a.bs, num_workers=a.workers)
    rows, feats = [], []
    for b in dl:
        x = b["image"].to(device)
        hard, o = infer(model, x, a.tta)
        res = {"pred": hard.cpu().numpy(), "soft": o["cdr"].cpu().numpy(), "feat": o["feat"].cpu().numpy()}
        res["m"] = o["margin"].cpu().numpy() if "margin" in o else np.zeros((len(x), 2))
        res["q"] = o["quantiles"].cpu().numpy() if "quantiles" in o else np.full((len(x), 2), np.nan)
        members = []
        if extras:
            members = [np.nanmean(hard.cpu().numpy(), 1)] + [np.nanmean(infer(m, x, a.tta)[0].cpu().numpy(), 1) for m in extras]
        if a.mc:
            members = [np.nanmean(infer(model, x, a.tta, mc=True)[0].cpu().numpy(), 1) for _ in range(a.mc)]
        for j, i in enumerate(b["idx"].tolist()):
            r = df.iloc[i]
            row = {"uid": r.uid, "dataset": r.dataset, "camera": r.camera, "role": r.role,
                   "patient_id": r.patient_id}
            for e in range(5):
                row[f"pred_e{e+1}"] = res["pred"][j, e]
                row[f"soft_e{e+1}"] = res["soft"][j, e]
                row[f"y_e{e+1}"] = r.get(f"cdr_e{e+1}", np.nan)
            row.update(m_lo=res["m"][j, 0], m_hi=res["m"][j, 1], q_lo=res["q"][j, 0], q_hi=res["q"][j, 1],
                       y_min=r.get("cdr_min", np.nan), y_max=r.get("cdr_max", np.nan),
                       decision_majority=r.get("decision_majority", ""))
            if members:
                mm = np.array([mem[j] for mem in members])
                row.update(ens_mean=np.nanmean(mm), ens_lo=np.nanmin(mm), ens_hi=np.nanmax(mm), ens_sd=np.nanstd(mm))
            rows.append(row)
            feats.append(res["feat"][j])
    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    np.save(str(a.out) + ".feat.npy", np.stack(feats))
    print(f"wrote {len(out)} rows -> {a.out}; roles {out.role.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
