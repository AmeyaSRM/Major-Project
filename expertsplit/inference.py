"""End-to-end inference for one photo, used by the demo app and the CLI.

photo -> FOV square (1280) -> disc centre (locator, else brightness fallback) -> 512 crop
      -> five expert heads -> per-head CDR -> band -> conformal widening -> referral outcome
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

from .cdr import hard_vcdr
from .data import MEAN, STD
from .prep import common as C

REFER_T = 0.6      # vertical CDR at or above which a screening programme would usually refer
CLEAR_T = 0.6
MIN_CAMERA_CALIB = 50   # photos of one camera needed before its own calibration is used


@dataclass
class Result:
    ok: bool
    message: str = ""
    crop: np.ndarray | None = None                 # 512x512x3 uint8
    p_disc: np.ndarray | None = None               # 5x512x512
    p_cup: np.ndarray | None = None
    head_cdr: list = field(default_factory=list)
    band: tuple = (np.nan, np.nan)
    interval: tuple = (np.nan, np.nan)
    outcome: str = ""
    centre_source: str = ""
    disc_found: bool = True
    box: tuple = ()                                # crop box on the 1280 px photo
    seconds: float = 0.0


def brightness_centre(img1280: Image.Image) -> tuple[float, float]:
    """Fallback disc finder: the disc is usually the brightest blob of the photo."""
    a = np.asarray(img1280.resize((320, 320))).astype(np.float32)
    v = 0.3 * a[..., 0] + 0.6 * a[..., 1] + 0.1 * a[..., 2]
    v = ndi.gaussian_filter(v, 8)
    fov = ndi.binary_erosion(a.max(2) > 20, iterations=12)
    v[~fov] = 0
    y, x = np.unravel_index(np.argmax(v), v.shape)
    return x * 4.0, y * 4.0


class Pipeline:
    def __init__(self, ckpt: str | Path, locator: str | Path | None = None, calibration: str | Path | None = None,
                 device: str | None = None):
        from .predict import load
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.cfg = load(ckpt, self.device)
        self.locator = None
        if locator and Path(locator).exists():
            from .model import ExpertSplitNet
            self.locator = ExpertSplitNet(n_experts=1, encoder="resnet18").to(self.device).eval()
            self.locator.load_state_dict(torch.load(locator, map_location=self.device)["model"])
        self.cal = json.load(open(calibration)) if calibration and Path(calibration).exists() else None

    def _tensor(self, im: Image.Image) -> torch.Tensor:
        a = (np.asarray(im, np.float32) / 255 - MEAN) / STD
        return torch.from_numpy(a.transpose(2, 0, 1).copy())[None].to(self.device)

    @torch.no_grad()
    def find_disc(self, img1280: Image.Image):
        if self.locator is not None:
            from .locate import centre_from_prob, SIZE
            p = self.locator(self._tensor(img1280.resize((SIZE, SIZE))))["p_disc"][0, 0].cpu().numpy()
            if p.max() > 0.5:
                x, y = centre_from_prob(p)
                return x * 1280 / SIZE, y * 1280 / SIZE, "locator model"
        x, y = brightness_centre(img1280)
        return x, y, "brightness fallback (no locator weights)"

    def __call__(self, photo: Image.Image, camera: str | None = None, centre: tuple | None = None) -> Result:
        import time
        t0 = time.time()
        r = self._run(photo, camera, centre)
        r.seconds = time.time() - t0
        return r

    @torch.no_grad()
    def _run(self, photo: Image.Image, camera: str | None = None, centre: tuple | None = None) -> Result:
        img, _ = C.process_image(photo, C.OUT_SIZE)
        a = np.asarray(img)
        if a.mean() < 8:
            return Result(False, "The photo is almost black, so it can't be graded (unusable).", outcome="unusable")
        if centre is None:
            cx, cy, src = self.find_disc(img)
        else:
            cx, cy, src = centre[0], centre[1], "manual"
        side = self.cfg["crop_frac"] * C.OUT_SIZE
        box = tuple(int(round(v)) for v in (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
        crop = img.crop(box)
        crop = crop.resize((self.cfg["size"], self.cfg["size"]), Image.BILINEAR)
        x = self._tensor(crop)
        o = self.model(x)
        o2 = self.model(torch.flip(x, dims=[-1]))
        pdisc = ((o["p_disc"] + torch.flip(o2["p_disc"], dims=[-1])) / 2)[0]
        pcup = ((o["p_cup"] + torch.flip(o2["p_cup"], dims=[-1])) / 2)[0]
        cdr = hard_vcdr((pdisc > 0.5).float(), (pcup > 0.5).float()).cpu().numpy()
        r = Result(True, crop=np.asarray(crop), p_disc=pdisc.cpu().numpy(), p_cup=pcup.cpu().numpy(),
                   head_cdr=[float(c) for c in cdr], centre_source=src, box=box)
        if np.all(~np.isfinite(cdr)) or (pdisc > 0.5).float().mean().item() < 0.002:
            r.disc_found, r.outcome = False, "unusable"
            r.message = "No optic disc found in the crop. Retake the photo or mark the disc by hand."
            return r
        lo, hi = float(np.nanmin(cdr)), float(np.nanmax(cdr))
        m = o.get("margin")
        if m is not None:
            lo, hi = lo - float(m[0, 0]), hi + float(m[0, 1])
        r.band = (lo, hi)
        if self.cal:
            q = self.cal["q_global"]
            # a per-camera quantile from a handful of photos can be huge (e.g. 18 Bosch photos),
            # so only use it when that camera had enough calibration photos
            n_cam = self.cal.get("n_camera", {}).get(camera, 0) if camera else 0
            if n_cam >= MIN_CAMERA_CALIB:
                q = self.cal["q_camera"][camera]
            w = q * ((float(np.nanmax(cdr)) - float(np.nanmin(cdr))) + self.cal["delta"])
            r.interval = (max(0.0, lo - w), min(1.0, hi + w))
        else:
            r.interval = (max(0.0, lo), min(1.0, hi))
            r.message = "No calibration file loaded, so the band is not yet a 90% interval."
        ilo, ihi = r.interval
        r.outcome = "refer" if ilo >= REFER_T else ("no referral" if ihi < CLEAR_T else "borderline: review")
        return r


def overlay(crop: np.ndarray, p_disc: np.ndarray, p_cup: np.ndarray) -> np.ndarray:
    """Draw each head's disc (green) and cup (blue) outline on the crop."""
    out = crop.copy()
    for e in range(p_disc.shape[0]):
        for prob, col in ((p_disc[e], (40, 220, 80)), (p_cup[e], (60, 140, 255))):
            m = prob > 0.5
            edge = m ^ ndi.binary_erosion(m, iterations=2)
            out[edge] = col
    return out
