"""Datasets: disc-centred crops with every expert's mask, for training and prediction.

Each manifest row points to a 1280 px FOV-square photo and up to five label PNGs.
A sample is a square crop of side `crop_frac * 1280` centred on the disc, resized to
`size` (512 by default). Training jitters the centre, scale and colour; evaluation
does not. The vertical axis is never flipped, because CDR is measured vertically.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

N_EXPERTS = 5
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_manifests(root: str | Path, names) -> pd.DataFrame:
    root = Path(root)
    dfs = []
    for n in names:
        p = root / n
        if p.exists():
            dfs.append(pd.read_csv(p, low_memory=False))
    if not dfs:
        raise FileNotFoundError(f"no manifests {names} under {root}")
    df = pd.concat(dfs, ignore_index=True)
    for e in range(1, N_EXPERTS + 1):
        if f"label_e{e}" not in df:
            df[f"label_e{e}"] = ""
        df[f"label_e{e}"] = df[f"label_e{e}"].fillna("")
    return df


class DiscCropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: str | Path, size: int = 512, crop_frac: float = 0.40,
                 train: bool = False, centre_col: tuple[str, str] = ("disc_cx", "disc_cy"),
                 with_labels: bool = True):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.size = size
        self.crop_frac = crop_frac
        self.train = train
        self.cx, self.cy = centre_col
        self.with_labels = with_labels

    def __len__(self):
        return len(self.df)

    def _crop_box(self, W, cx, cy):
        side = self.crop_frac * W
        if self.train:
            side *= random.uniform(0.85, 1.15)
            cx += random.uniform(-0.12, 0.12) * side
            cy += random.uniform(-0.12, 0.12) * side
        if not (math.isfinite(cx) and math.isfinite(cy)):
            cx = cy = W / 2
        return (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(self.root / r.img_path).convert("RGB")
        W = img.size[0]
        box = self._crop_box(W, float(r.get(self.cx, np.nan)), float(r.get(self.cy, np.nan)))
        box_i = tuple(int(round(v)) for v in box)
        angle = random.uniform(-10, 10) if self.train else 0.0
        hflip = self.train and random.random() < 0.5

        def geo(im, resample):
            im = im.crop(box_i)
            if angle:
                im = im.rotate(angle, resample=resample)
            im = im.resize((self.size, self.size), resample)
            return im.transpose(Image.FLIP_LEFT_RIGHT) if hflip else im

        x = geo(img, Image.BILINEAR)
        if self.train:
            x = ImageEnhance.Brightness(x).enhance(random.uniform(0.75, 1.25))
            x = ImageEnhance.Contrast(x).enhance(random.uniform(0.75, 1.25))
            x = ImageEnhance.Color(x).enhance(random.uniform(0.7, 1.3))
        a = (np.asarray(x, np.float32) / 255.0 - MEAN) / STD
        out = {"image": torch.from_numpy(a.transpose(2, 0, 1).copy()), "idx": i}
        if self.with_labels:
            labs = np.zeros((N_EXPERTS, 2, self.size, self.size), np.float32)
            valid = np.zeros(N_EXPERTS, np.float32)
            for e in range(N_EXPERTS):
                p = r.get(f"label_e{e+1}", "")
                if isinstance(p, str) and p:
                    lab = np.asarray(geo(Image.open(self.root / p), Image.NEAREST))
                    labs[e, 0] = (lab & 1) > 0
                    labs[e, 1] = (lab & 2) > 0
                    valid[e] = 1.0
            out["labels"] = torch.from_numpy(labs)
            out["valid"] = torch.from_numpy(valid)
        return out


def camera_folds(df: pd.DataFrame, target: str, calib_frac: float = 0.2, seed: int = 0):
    """Leave-one-camera-out: train/calib from the other cameras, test = every image of `target`."""
    rng = np.random.default_rng(seed)
    src = df[df.camera != target]
    tgt = df[df.camera == target]
    pats = rng.permutation(np.array(sorted(src.patient_id.unique()), dtype=object))
    n_cal = max(1, int(round(calib_frac * len(pats))))
    cal_p = set(pats[:n_cal])
    return src[~src.patient_id.isin(cal_p)], src[src.patient_id.isin(cal_p)], tgt


def patient_split(df: pd.DataFrame, fracs=(0.8, 0.2), seed: int = 0):
    """Split rows by patient so no patient lands on both sides."""
    rng = np.random.default_rng(seed)
    pats = rng.permutation(np.array(sorted(df.patient_id.unique()), dtype=object))
    cuts = np.cumsum([int(round(f * len(pats))) for f in fracs[:-1]])
    groups = np.split(pats, cuts)
    return [df[df.patient_id.isin(set(g))] for g in groups]


def fov_box(row) -> dict:
    return json.loads(row["fov_box"])
