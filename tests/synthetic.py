"""Fully synthetic Chaksu/PAPILA/GRAPE look-alikes with KNOWN cup-to-disc ratios.

Each 'photo' is a dark-red disc of retina with a bright optic disc (ellipse) and a brighter
cup (ellipse) drawn inside it; each of five 'experts' draws the cup slightly differently, so
the true per-expert vertical CDRs are known exactly. Used by the automated tests; no real
patient data is needed to run them.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 900, 700


def ellipse(draw, cx, cy, rx, ry, fill):
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=fill)


def make_case(rng, cdr_true):
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    ellipse(d, W / 2, H / 2, 330, 330, (150, 60, 30))
    cx, cy = W / 2 + rng.uniform(-120, 120), H / 2 + rng.uniform(-80, 80)
    ry = rng.uniform(55, 70)
    ellipse(d, cx, cy, ry * 0.9, ry, (235, 170, 110))
    ellipse(d, cx, cy, ry * 0.9 * cdr_true, ry * cdr_true, (250, 225, 190))
    a = np.asarray(img).astype(np.float32) + rng.normal(0, 4, (H, W, 3))
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    experts = []
    for e in range(5):
        k = cdr_true + rng.uniform(-0.06, 0.06)
        disc = Image.new("L", (W, H), 0)
        cup = Image.new("L", (W, H), 0)
        ellipse(ImageDraw.Draw(disc), cx, cy, ry * 0.9, ry, 255)
        ellipse(ImageDraw.Draw(cup), cx, cy, ry * 0.9 * k, ry * k, 255)
        dh = (np.asarray(disc) > 127).any(1).sum()
        ch = (np.asarray(cup) > 127).any(1).sum()
        experts.append((disc, cup, ch / dh))
    return img, experts


def to_bytes(im, fmt):
    b = io.BytesIO()
    im.save(b, fmt)
    return b.getvalue()


def make_chaksu_zip(path, split, n_per_cam=4, seed=0):
    rng = np.random.default_rng(seed)
    truth = {}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"__MACOSX/{split}/._x", b"")
        for cam, ext, fmt, suffix in (("Remidio", ".tif", "TIFF", "-1"), ("Forus", ".png", "PNG", ""), ("Bosch", ".JPG", "JPEG", "")):
            dec = ["Images,Expert 1,Expert 2,Expert 3,Expert 4,Expert 5"]
            for k in range(n_per_cam):
                name = f"IMG_{k:04d}"
                img, ex = make_case(rng, rng.uniform(0.3, 0.8))
                z.writestr(f"{split}/1.0_Original_Fundus_Images/{cam}/{name}{ext}", to_bytes(img, fmt))
                for e, (disc, cup, c) in enumerate(ex, 1):
                    mfmt = "TIFF" if ext == ".tif" else "PNG"
                    mext = ".tif" if ext == ".tif" else ".png"
                    z.writestr(f"{split}/3.0_Doctors_Annotations_Binary_OD_OC/Expert {e}/{cam}/Disc/{name}{suffix}{mext}", to_bytes(disc, mfmt))
                    z.writestr(f"{split}/3.0_Doctors_Annotations_Binary_OD_OC/Expert {e}/{cam}/Cup/{name}{suffix}{mext}", to_bytes(cup, mfmt))
                    truth[(cam, name.lower(), e)] = c
                dec.append(f"{name}.jpg-{name}-1.jpg," + ",".join(["NORMAL", "GLAUCOMA SUSPECT"][(k + e) % 2] for e in range(5)))
            z.writestr(f"{split}/6.0_Glaucoma_Decision/Majority/Glaucoma_Decision_Majority_{cam}.csv", "\ufeff" + "\n".join(dec))
    return truth


def make_papila(root: Path, n=3, seed=1):
    rng = np.random.default_rng(seed)
    base = root / "PAPILA"
    (base / "FundusImages").mkdir(parents=True, exist_ok=True)
    (base / "ExpertsSegmentations" / "Contours").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        for eye in ("OD", "OS"):
            img, ex = make_case(rng, 0.5)
            pid = f"RET{i+1:03d}{eye}"
            img.save(base / "FundusImages" / f"{pid}.jpg", quality=95)
            for e in (1, 2):
                for kind, m in (("disc", ex[e][0]), ("cup", ex[e][1])):
                    ys, xs = np.nonzero(np.asarray(m) > 127)
                    cx, cy = xs.mean(), ys.mean()
                    rx, ry = (xs.max() - xs.min() + 1) / 2, (ys.max() - ys.min() + 1) / 2
                    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
                    pts = np.c_[cx + rx * np.cos(t), cy + ry * np.sin(t)]
                    np.savetxt(base / "ExpertsSegmentations" / "Contours" / f"{pid}_{kind}_exp{e}.txt", pts)
    return base
