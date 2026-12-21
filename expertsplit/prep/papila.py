"""PAPILA (two experts, contour files) -> same small format as Chaksu.

Accepts PAPILA.zip or the extracted folder. Expert contours
ExpertsSegmentations/Contours/RET###{OD,OS}_{disc,cup}_exp{1,2}.txt are rasterised at
full resolution, then cropped/resized exactly like the photo.

    python -m expertsplit.prep.papila --src PAPILA.zip --out data/
"""
from __future__ import annotations

import argparse
import io
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from .chaksu import write_rows

RE_IMG = re.compile(r"(RET\d{3})(OD|OS)\.(jpe?g|png|tif)$", re.I)
RE_CONT = re.compile(r"(RET\d{3})(OD|OS)_(disc|cup)_exp(\d)\.txt$", re.I)
DIAG = {0: "healthy", 1: "glaucoma", 2: "suspect"}


class Source:
    def __init__(self, src: str):
        self.p = Path(src)
        if self.p.suffix.lower() == ".zip":
            self.z = zipfile.ZipFile(self.p)
            self.names = [n for n in self.z.namelist() if not C.JUNK_RE.search(n)]
        else:
            self.z = None
            self.names = [str(q.relative_to(self.p)).replace("\\", "/") for q in self.p.rglob("*") if q.is_file()]

    def read(self, name: str) -> bytes:
        return self.z.read(name) if self.z else (self.p / name).read_bytes()


def read_contour(data: bytes) -> np.ndarray:
    vals = np.array([float(x) for x in data.decode().split()], dtype=float)
    return vals.reshape(-1, 2)


def read_clinical(src: Source) -> dict:
    """{(patient 'RET002', eye 'OD'): {age, gender, diagnosis, vf_md, ...}}"""
    info = {}
    for eye in ("od", "os"):
        cand = [n for n in src.names if n.lower().endswith(f"patient_data_{eye}.xlsx")]
        if not cand:
            continue
        df = pd.read_excel(io.BytesIO(src.read(cand[0])), header=None)
        head = [str(x) if not pd.isna(x) else "" for x in df.iloc[1]]
        for _, r in df.iloc[3:].iterrows():
            if pd.isna(r.iloc[0]):
                continue
            pid = "RET" + str(r.iloc[0]).strip().lstrip("#").zfill(3)
            d = {}
            for h, v in zip(head, r.values):
                if h and h != "ID":
                    d[h.strip().lower()] = v
            dg = d.get("diagnosis")
            d["diagnosis_label"] = DIAG.get(int(dg), "") if pd.notna(dg) else ""
            info[(pid, eye.upper())] = d
    return info


def run(src_path: str, out: str, size: int = C.OUT_SIZE, limit: int | None = None) -> Path:
    t0 = time.time()
    out = Path(out)
    (out / "papila" / "images").mkdir(parents=True, exist_ok=True)
    (out / "papila" / "labels").mkdir(parents=True, exist_ok=True)
    src = Source(src_path)
    imgs = {}
    conts = defaultdict(dict)
    for n in src.names:
        base = n.split("/")[-1]
        m = RE_IMG.match(base)
        if m and "fundusimages" in n.lower():
            imgs[(m.group(1).upper(), m.group(2).upper())] = n
        m = RE_CONT.match(base)
        if m:
            conts[(m.group(1).upper(), m.group(2).upper())][(int(m.group(4)), m.group(3).lower())] = n
    clin = read_clinical(src)
    stats = Counter()
    rows = []
    for i, (pid, eye) in enumerate(sorted(imgs)):
        if limit and i >= limit:
            break
        im = C.open_image_bytes(src.read(imgs[(pid, eye)]))
        small, box = C.process_image(im, size)
        uid = f"papila_{pid}{eye}"
        rel = f"papila/images/{uid}.jpg"
        C.save_jpeg(small, out / rel)
        row = {"dataset": "papila", "uid": uid, "official_split": "external", "camera": "Topcon_PAPILA",
               "image_key": f"{pid}{eye}", "patient_id": f"papila_{pid}", "eye": eye, "img_path": rel,
               "source_member": imgs[(pid, eye)], "fov_box": box.to_json(), "n_experts": 0}
        cdrs, union = [], None
        for e in (1, 2):
            c = conts.get((pid, eye), {})
            if (e, "disc") in c and (e, "cup") in c:
                dfull = C.polygon_mask(read_contour(src.read(c[(e, "disc")])), box.orig_w, box.orig_h)
                cfull = C.polygon_mask(read_contour(src.read(c[(e, "cup")])), box.orig_w, box.orig_h)
                cdr = C.vertical_cdr(dfull, cfull)
                d, cu = C.mask_to_out(dfull, box, size), C.mask_to_out(cfull, box, size)
                lab_rel = f"papila/labels/{uid}_e{e}.png"
                C.save_label(C.encode_label(d, cu, d.shape), out / lab_rel)
                row[f"label_e{e}"], row[f"cdr_e{e}"] = lab_rel, cdr
                union = d if union is None else (union | d)
                row["n_experts"] += 1
                cdrs.append(cdr)
                stats["experts"] += 1
            else:
                row[f"label_e{e}"], row[f"cdr_e{e}"] = "", float("nan")
                stats["missing_expert"] += 1
        for e in (3, 4, 5):
            row[f"label_e{e}"], row[f"cdr_e{e}"] = "", float("nan")
        if cdrs:
            row.update(cdr_min=min(cdrs), cdr_max=max(cdrs), cdr_mean=float(np.mean(cdrs)),
                       cdr_median=float(np.median(cdrs)))
        if union is not None:
            cx, cy, dd = C.disc_centre(union)
            row.update(disc_cx=cx, disc_cy=cy, disc_diam=dd)
        cl = clin.get((pid, eye), {})
        row["decision_majority"] = cl.get("diagnosis_label", "")
        row["age"] = cl.get("age", "")
        row["vf_md"] = cl.get("vf_md", "")
        rows.append(row)
        stats["images"] += 1
    man = out / "manifest_papila.csv"
    write_rows(rows, man)
    print(f"PAPILA: {dict(stats)} in {time.time()-t0:.0f}s -> {man}")
    return man


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="PAPILA.zip or extracted folder")
    ap.add_argument("--out", default="data")
    ap.add_argument("--size", type=int, default=C.OUT_SIZE)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    run(a.src, a.out, a.size, a.limit)


if __name__ == "__main__":
    main()
