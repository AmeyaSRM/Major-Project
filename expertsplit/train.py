"""Train the five-expert disc/cup model.

Folds
  official      Chaksu train -> train/val/calib by image; Chaksu test = test
  loco:<Camera> train/val/calib from the other two cameras (train+test pooled),
                test = every image of <Camera> (leave-one-camera-out)

Variants (see model.VARIANTS): A Dice only, B +CDR loss, C +coverage loss, D B+C, E quantile head.

Example (RTX 3050, 4 GB):
    python -m expertsplit.train --data data --fold official --variant D --epochs 60 --bs 4 --amp --pretrained --out runs/D_official
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import DiscCropDataset, load_manifests, patient_split
from .losses import total_loss
from .model import VARIANTS, build_model

CHAKSU = ["manifest_chaksu_train.csv", "manifest_chaksu_test.csv"]


def make_splits(df: pd.DataFrame, fold: str, seed: int, val_frac=0.1, calib_frac=0.2):
    df = df[df.n_experts > 0]
    if fold == "official":
        src, test = df[df.official_split == "train"], df[df.official_split == "test"]
    elif fold.startswith("loco:"):
        cam = fold.split(":", 1)[1]
        if cam not in set(df.camera):
            raise SystemExit(f"camera {cam!r} not in data ({sorted(set(df.camera))})")
        src, test = df[df.camera != cam], df[df.camera == cam]
    else:
        raise SystemExit(f"unknown fold {fold}")
    tr, va, ca = patient_split(src, (1 - val_frac - calib_frac, val_frac, calib_frac), seed)
    return {"train": tr, "val": va, "calib": ca, "test": test}


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def load_scaler(scaler, state) -> None:
    """Restore the mixed-precision scaler when resuming. A checkpoint saved without a GPU (or without
    --amp) has an empty scaler state; in that case the scaler simply starts fresh."""
    if state and scaler.is_enabled():
        scaler.load_state_dict(state)


def run_epoch(model, loader, cfg, device, opt=None, scaler=None):
    train = opt is not None
    model.train(train)
    agg, n = {}, 0
    for step, b in enumerate(loader):
        x = b["image"].to(device, non_blocking=True)
        y = b["labels"].to(device, non_blocking=True)
        v = b["valid"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cfg.amp and device.type == "cuda"):
            with torch.set_grad_enabled(train):
                out = model(x)
        with torch.set_grad_enabled(train):
            loss, logs = total_loss(out, y, v, cfg)
        if train:
            scaler.scale(loss / cfg.accum).backward()
            if (step + 1) % cfg.accum == 0 or step + 1 == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        for k, val in logs.items():
            agg[k] = agg.get(k, 0.0) + val * len(x)
        n += len(x)
    return {k: v / max(n, 1) for k, v in agg.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--fold", default="official")
    ap.add_argument("--variant", default="D", choices=list(VARIANTS))
    ap.add_argument("--encoder", default="resnet34", choices=["resnet18", "resnet34"])
    ap.add_argument("--head-type", default="multi", choices=["multi", "film"])
    ap.add_argument("--pretrained", action="store_true", help="ImageNet encoder weights (downloads once)")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--crop-frac", type=float, default=0.40)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation steps (effective batch = bs*accum)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--max-train", type=int, default=0, help="cap training images (smoke tests)")
    ap.add_argument("--w-cdr", type=float, default=2.0)
    ap.add_argument("--w-cov", type=float, default=5.0)
    ap.add_argument("--w-width", type=float, default=0.1)
    ap.add_argument("--cov-s", type=float, default=0.02)
    ap.add_argument("--w-q", type=float, default=2.0)
    ap.add_argument("--q-lo", type=float, default=0.1)
    ap.add_argument("--q-hi", type=float, default=0.9)
    ap.add_argument("--warmup-dice-epochs", type=int, default=5,
                    help="epochs of segmentation-only loss before CDR/coverage terms switch on")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if it exists (e.g. after a Colab disconnect)")
    ap.add_argument("--out", required=True)
    cfg = ap.parse_args(argv)
    cdr_l, cov_l, _ = VARIANTS[cfg.variant]
    seed_all(cfg.seed)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)

    df = load_manifests(cfg.data, CHAKSU)
    splits = make_splits(df, cfg.fold, cfg.seed)
    if cfg.max_train:
        splits["train"] = splits["train"].head(cfg.max_train)
    for k, d in splits.items():
        d[["uid"]].assign(role=k).to_csv(out / f"split_{k}.csv", index=False)
    print({k: len(v) for k, v in splits.items()}, "| cameras in test:", sorted(set(splits["test"].camera)))
    json.dump(vars(cfg), open(out / "config.json", "w"), indent=2)

    mk = lambda d, tr: DiscCropDataset(d, cfg.data, cfg.size, cfg.crop_frac, train=tr)
    dl_tr = DataLoader(mk(splits["train"], True), batch_size=cfg.bs, shuffle=True, drop_last=len(splits["train"]) > cfg.bs,
                       num_workers=cfg.workers, pin_memory=device.type == "cuda", persistent_workers=cfg.workers > 0)
    dl_va = DataLoader(mk(splits["val"], False), batch_size=cfg.bs, num_workers=cfg.workers)

    model = build_model(cfg.variant, encoder=cfg.encoder, pretrained=cfg.pretrained, head_type=cfg.head_type).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda e: min(1.0, (e + 1) / 3) * 0.5 * (1 + math.cos(math.pi * min(e, cfg.epochs) / cfg.epochs)))
    scaler = torch.amp.GradScaler(enabled=cfg.amp and device.type == "cuda")
    best, bad, start = float("inf"), 0, 0
    if (out / "done.txt").exists():
        print("already finished:", out)
        return
    if cfg.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            load_scaler(scaler, ck.get("scaler"))
            best, bad = ck["best"], ck["bad"]
        start = ck["epoch"] + 1
        print(f"resuming from epoch {start} (best val {best:.4f})")
    if start >= cfg.epochs:
        print("already finished:", out)
        return
    log_path = out / "log.csv"
    old_fields = None
    if start and log_path.exists():
        # keep the columns of the existing log, so resumed rows line up with its header
        with open(log_path, newline="") as f:
            old_fields = next(csv.reader(f), None)
    log = open(log_path, "a" if start else "w", newline="")
    writer = csv.DictWriter(log, fieldnames=old_fields) if old_fields else None
    for ep in range(start, cfg.epochs):
        t0 = time.time()
        warm = ep < cfg.warmup_dice_epochs
        cfg.cdr_loss, cfg.cov_loss = cdr_l and not warm, cov_l and not warm
        tr = run_epoch(model, dl_tr, cfg, device, opt, scaler)
        # validation always scores the full objective of the variant
        cfg.cdr_loss, cfg.cov_loss = cdr_l, cov_l
        with torch.no_grad():
            va = run_epoch(model, dl_va, cfg, device)
        sched.step()
        row = {"epoch": ep, "time_s": round(time.time() - t0, 1), **{f"train_{k}": round(v, 5) for k, v in tr.items()},
               **{f"val_{k}": round(v, 5) for k, v in va.items()}}
        if writer is None:
            writer = csv.DictWriter(log, fieldnames=list(row))
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in writer.fieldnames})
        log.flush()
        print(f"ep {ep:3d} train {tr['loss']:.4f} val {va['loss']:.4f} val_cdr_mae {va['cdr_mae']:.4f} ({row['time_s']}s)", flush=True)
        score = va["loss"]
        improved = score < best and not warm
        if improved:
            best, bad = score, 0
            torch.save({"model": model.state_dict(), "cfg": vars(cfg), "epoch": ep}, out / "best.pt")
        elif not warm:
            bad += 1
        # save to a temp name first so a disconnect mid-write can't corrupt last.pt
        torch.save({"model": model.state_dict(), "cfg": vars(cfg), "epoch": ep, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "best": best, "bad": bad},
                   out / "last.tmp")
        (out / "last.tmp").replace(out / "last.pt")
        if bad >= cfg.patience:
            print("early stop")
            break
    if not (out / "best.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        torch.save({"model": ck["model"], "cfg": ck["cfg"], "epoch": ck["epoch"]}, out / "best.pt")
    (out / "done.txt").write_text(f"finished at epoch {ep}, best val loss {best:.5f}\n")
    print("done ->", out / "best.pt")


if __name__ == "__main__":
    main()
