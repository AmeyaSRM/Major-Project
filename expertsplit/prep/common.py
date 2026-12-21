"""Shared preprocessing: field-of-view crop, resize, label encoding, vertical CDR.

Every fundus photo is cropped to a square around its circular field of view (FOV)
and resized to OUT_SIZE (default 1280 px). Masks get exactly the same crop and are
resized with nearest-neighbour, so they stay binary.

Label PNGs store one expert's annotation in one 8-bit image:
    bit 0 (value 1) = optic disc, bit 1 (value 2) = optic cup.
So 0 = background, 1 = disc rim, 3 = cup inside disc, 2 = cup outside disc (an
annotation error, counted in the manifest).
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, asdict

import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None  # Remidio TIFFs are large but trusted dataset files

OUT_SIZE = 1280
JPEG_QUALITY = 92
CAMERA_NAMES = ("Bosch", "Forus", "Remidio")
JUNK_RE = re.compile(r"(__MACOSX/|/\._|\.DS_Store$|Thumbs\.db$)", re.I)
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


@dataclass
class FovBox:
    """Square crop (may extend past the image; padded with black) in original pixels."""
    x0: int
    y0: int
    side: int
    orig_w: int
    orig_h: int

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> "FovBox":
        return FovBox(**json.loads(s))


def open_image_bytes(data: bytes) -> Image.Image:
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


def find_fov(rgb: Image.Image, thresh: int = 20) -> FovBox:
    """Bounding square of the bright circular field of view.

    Works on a downscaled copy for speed. Falls back to the whole image if the
    threshold finds nothing sensible.
    """
    w, h = rgb.size
    scale = 512 / max(w, h)
    small = rgb.convert("RGB").resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    a = np.asarray(small).astype(np.int32)
    mask = a.max(axis=2) > thresh
    rows = np.where(mask.mean(axis=1) > 0.02)[0]
    cols = np.where(mask.mean(axis=0) > 0.02)[0]
    if len(rows) < 10 or len(cols) < 10:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, x1 = cols[0] / scale, (cols[-1] + 1) / scale
        y0, y1 = rows[0] / scale, (rows[-1] + 1) / scale
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = int(round(max(x1 - x0, y1 - y0)))
    return FovBox(int(round(cx - side / 2)), int(round(cy - side / 2)), side, w, h)


def crop_square(im: Image.Image, box: FovBox, out: int, resample) -> Image.Image:
    """Crop the FOV square (padding with zeros outside the image) and resize to out x out."""
    region = (box.x0, box.y0, box.x0 + box.side, box.y0 + box.side)
    # PIL pads with zeros when the crop box leaves the image.
    return im.crop(region).resize((out, out), resample)


def process_image(im: Image.Image, out: int = OUT_SIZE) -> tuple[Image.Image, FovBox]:
    rgb = im.convert("RGB")
    box = find_fov(rgb)
    return crop_square(rgb, box, out, Image.LANCZOS), box


def binarize(im: Image.Image) -> np.ndarray:
    a = np.asarray(im.convert("L"))
    return a > 127


def mask_to_out(mask: np.ndarray, box: FovBox, out: int = OUT_SIZE) -> np.ndarray:
    m = Image.fromarray((mask.astype(np.uint8) * 255))
    if m.size != (box.orig_w, box.orig_h):
        # Some datasets store masks at a different size than the photo; align first.
        m = m.resize((box.orig_w, box.orig_h), Image.NEAREST)
    return np.asarray(crop_square(m, box, out, Image.NEAREST)) > 127


def encode_label(disc: np.ndarray | None, cup: np.ndarray | None, shape) -> np.ndarray:
    lab = np.zeros(shape, np.uint8)
    if disc is not None:
        lab |= disc.astype(np.uint8)
    if cup is not None:
        lab |= (cup.astype(np.uint8) << 1)
    return lab


def decode_label(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (lab & 1).astype(bool), (lab & 2).astype(bool)


def vertical_extent(mask: np.ndarray) -> int:
    rows = np.where(mask.any(axis=1))[0]
    return int(rows[-1] - rows[0] + 1) if len(rows) else 0


def vertical_cdr(disc: np.ndarray, cup: np.ndarray) -> float:
    """Vertical cup-to-disc ratio from binary masks (NaN if the disc is empty)."""
    d = vertical_extent(disc)
    if d == 0:
        return float("nan")
    return vertical_extent(cup) / d


def disc_centre(disc: np.ndarray) -> tuple[float, float, float]:
    """(cx, cy, vertical diameter) of a binary disc mask, NaN if empty."""
    ys, xs = np.nonzero(disc)
    if len(xs) == 0:
        return float("nan"), float("nan"), float("nan")
    return float(xs.mean()), float(ys.mean()), float(vertical_extent(disc))


def polygon_mask(points: np.ndarray, w: int, h: int) -> np.ndarray:
    m = Image.new("L", (w, h), 0)
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) >= 3:
        ImageDraw.Draw(m).polygon(pts, fill=255)
    return np.asarray(m) > 127


def save_jpeg(im: Image.Image, path, quality: int = JPEG_QUALITY) -> None:
    im.save(path, "JPEG", quality=quality, subsampling=0 if quality >= 95 else 2, optimize=True)


def save_label(lab: np.ndarray, path) -> None:
    Image.fromarray(lab).save(path, "PNG", optimize=True)


def norm_key(stem: str) -> str:
    """Normalise an image/mask stem so '96', 'IMG_3709-1' and 'IMG_3709' style names match."""
    s = stem.strip()
    s = re.sub(r"\.(png|jpe?g|tiff?|bmp)$", "", s, flags=re.I)
    return s.lower()


def strip_variant(key: str) -> str:
    """'img_3709-1' -> 'img_3709' (Chaksu annotation files carry a '-1' suffix)."""
    return re.sub(r"[-_ ]\d$", "", key)
