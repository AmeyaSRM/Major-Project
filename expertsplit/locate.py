"""Optic-disc locator: finds the disc centre on the whole photo so test crops need no labels.

    python -m expertsplit.locate train   --data data --out runs/locator --epochs 30 --amp --pretrained
    python -m expertsplit.locate predict --data data --ckpt runs/locator/best.pt

`predict` adds pred_cx, pred_cy (1280-px coordinates) to every manifest in --data (a copy of
each original is kept as *.bak.csv). Then use `predict.py --centre pred` for label-free crops.
Trains on Chaksu train only, so Chaksu test, PAPILA and GRAPE stay unseen.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage as ndi
from torch.utils.data import DataLoader, Dataset

from .data import MEAN, STD, load_manifests
from .losses import dice_bce
from .model import ExpertSplitNet

SIZE = 512


class FullImage(Dataset):
    def __init__(self, df, root, train):
        self.df, self.root, self.train = df.reset_index(drop=True), Path(root), train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        im = Image.open(self.root / r.img_path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        disc = np.zeros((SIZE, SIZE), np.float32)
        for e in range(1, 6):
            p = r.get(f"label_e{e}", "")
            if isinstance(p, str) and p:
                disc = np.maximum(disc, (np.asarray(Image.open(self.root / p).resize((SIZE, SIZE), Image.NEAREST)) & 1).astype(np.float32))
        a = (np.asarray(im, np.float32) / 255 - MEAN) / STD
        if self.train and np.random.rand() < 0.5:
            a, disc = a[:, ::-1], disc[:, ::-1]
        return {"image": torch.from_numpy(a.transpose(2, 0, 1).copy()), "disc": torch.from_numpy(disc.copy()), "idx": i}


def centre_from_prob(p: np.ndarray):
    m = p > 0.5
    if not m.any():
        y, x = np.unravel_index(np.argmax(p), p.shape)
        return float(x), float(y)
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    ys, xs = np.nonzero(lab == k)
    return float(xs.mean()), float(ys.mean())


def train(a):
    if (Path(a.out) / "done.txt").exists():
        print("locator already trained:", a.out)
        return
    device = torch.device(a.device)
    df = load_manifests(a.data, ["manifest_chaksu_train.csv"])
    df = df[df.n_experts > 0].sample(frac=1, random_state=0)
    n_val = max(1, int(0.1 * len(df)))
    va, tr = df.iloc[:n_val], df.iloc[n_val:]
    m = ExpertSplitNet(n_experts=1, encoder="resnet18", pretrained=a.pretrained).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=a.amp and device.type == "cuda")
    dl = DataLoader(FullImage(tr, a.data, True), batch_size=a.bs, shuffle=True, num_workers=a.workers)
    dv = DataLoader(FullImage(va, a.data, False), batch_size=a.bs, num_workers=a.workers)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    best = 1e9
    for ep in range(a.epochs):
        m.train()
        for b in dl:
            x, y = b["image"].to(device), b["disc"].to(device)[:, None]
            with torch.autocast(device.type, dtype=torch.float16, enabled=a.amp and device.type == "cuda"):
                o = m(x)
            loss = dice_bce(o["p_disc"], y, torch.ones(len(x), 1, device=device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        m.eval()
        err = []
        with torch.no_grad():
            for b in dv:
                p = m(b["image"].to(device))["p_disc"][:, 0].cpu().numpy()
                for k, i in enumerate(b["idx"].tolist()):
                    r = va.iloc[i]
                    cx, cy = centre_from_prob(p[k])
                    err.append(np.hypot(cx * 1280 / SIZE - r.disc_cx, cy * 1280 / SIZE - r.disc_cy) / max(r.disc_diam, 1))
        e = float(np.mean(err))
        print(f"ep {ep} val centre error = {e:.3f} disc diameters", flush=True)
        if e < best:
            best = e
            torch.save({"model": m.state_dict()}, out / "best.pt")
    (out / "done.txt").write_text(f"best centre error {best:.4f} disc diameters\n")
    print("best", best, "->", out / "best.pt")


@torch.no_grad()
def predict(a):
    device = torch.device(a.device)
    m = ExpertSplitNet(n_experts=1, encoder="resnet18").to(device).eval()
    m.load_state_dict(torch.load(a.ckpt, map_location=device)["model"])
    for man in sorted(m for m in Path(a.data).glob("manifest_*.csv") if ".bak" not in m.name):
        df = pd.read_csv(man, low_memory=False)
        has = df.img_path.fillna("") != ""
        dfi = df[has]
        cx = np.full(len(df), np.nan)
        cy = np.full(len(df), np.nan)
        dl = DataLoader(FullImage(dfi, a.data, False), batch_size=a.bs, num_workers=a.workers)
        rows = np.where(has)[0]
        for b in dl:
            p = m(b["image"].to(device))["p_disc"][:, 0].cpu().numpy()
            for k, i in enumerate(b["idx"].tolist()):
                x, y = centre_from_prob(p[k])
                cx[rows[i]], cy[rows[i]] = x * 1280 / SIZE, y * 1280 / SIZE
        shutil.copy(man, man.with_suffix(".bak.csv"))
        df["pred_cx"], df["pred_cy"] = cx, cy
        df.to_csv(man, index=False)
        if "disc_cx" in df:
            d = np.hypot(df.pred_cx - df.disc_cx, df.pred_cy - df.disc_cy) / df.disc_diam.clip(lower=1)
            print(f"{man.name}: median centre error {np.nanmedian(d):.3f} disc diameters, "
                  f"{np.nanmean(d > 0.5):.1%} off by more than half a disc")
        else:
            print(f"{man.name}: centres added")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "predict"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/locator")
    ap.add_argument("--ckpt", default="runs/locator/best.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    train(a) if a.cmd == "train" else predict(a)


if __name__ == "__main__":
    main()
