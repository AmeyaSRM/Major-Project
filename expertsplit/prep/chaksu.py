"""Stream Chaksu Train.zip / Test.zip into small training files without extracting.

Reads only what the model needs:
  1.0_Original_Fundus_Images/<Camera>/<id>.<ext>                -> images
  3.0_Doctors_Annotations_Binary_OD_OC/Expert k/<Camera>/{Disc,Cup}/<id>  -> five experts' masks
  6.0_Glaucoma_Decision/*Majority*<Camera>*.csv                 -> per-expert decisions
Everything else (2.0 overlays, 4.0 fusion images, 5.0 fused masks) is skipped,
which is where most of the 230 GB unzipped size sits.

Two passes over the zip: pass 1 handles images (finds the FOV crop of each),
pass 2 handles masks (needs the crop of its image). Each member is decompressed
in memory, resized, written small, and dropped.

Usage:
    python -m expertsplit.prep.chaksu --zip Train.zip --split train --out data/
    python -m expertsplit.prep.chaksu --zip Test.zip  --split test  --out data/
    python -m expertsplit.prep.chaksu --zip Train.zip --list        # just show what is inside
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import common as C

N_EXPERTS = 5
RE_EXPERT = re.compile(r"expert[ _-]?(\d)", re.I)


def camera_of(path: str) -> str | None:
    low = path.lower()
    for cam in C.CAMERA_NAMES:
        if f"/{cam.lower()}/" in f"/{low}" or f"_{cam.lower()}" in low:
            return cam
    return None


def classify(name: str):
    """Return ('image', cam, key) | ('mask', cam, key, expert, 'disc'|'cup') | ('decision', cam) | None."""
    if name.endswith("/") or C.JUNK_RE.search(name):
        return None
    parts = name.split("/")
    low = name.lower()
    base = parts[-1]
    stem, ext = os.path.splitext(base)
    cam = camera_of(name)
    if ext.lower() == ".csv" and ("decision" in low or "6.0" in low):
        if "majority" in base.lower() and "comparison" not in base.lower() and cam:
            return ("decision", cam)
        return None
    if ext.lower() not in C.IMG_EXT or cam is None:
        return None
    key = C.norm_key(stem)
    if any(p.lower().startswith("1.0") or "original" in p.lower() for p in parts[:-1]):
        return ("image", cam, key)
    if any(p.lower().startswith("3.0") or "binary" in p.lower() for p in parts[:-1]):
        m = RE_EXPERT.search(name)
        kinds = [p.lower() for p in parts[:-1]]
        kind = "disc" if any(k in ("disc", "od", "disk") for k in kinds) else (
            "cup" if any(k in ("cup", "oc") for k in kinds) else None)
        if m and kind:
            return ("mask", cam, key, int(m.group(1)), kind)
    return None


def list_zip(zpath: str) -> None:
    with zipfile.ZipFile(zpath) as z:
        tops = Counter()
        kinds = Counter()
        size = Counter()
        for info in z.infolist():
            top = "/".join(info.filename.split("/")[:2])
            tops[top] += 1
            size[top] += info.file_size
            c = classify(info.filename)
            kinds[(c[0], c[1]) if c else ("skipped", "")] += 1
        print(f"{zpath}: {len(z.infolist())} entries")
        for t, n in tops.most_common():
            print(f"  {t:70s} {n:6d} files {size[t]/1e9:8.2f} GB unzipped")
        print("Recognised:")
        for k, n in sorted(kinds.items()):
            print(f"  {k}: {n}")


def read_decisions(data: bytes, cam: str) -> dict:
    out = {}
    text = data.decode("utf-8-sig", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return out
    header = [h.strip() for h in rows[0]]
    for r in rows[1:]:
        if not r or not r[0].strip():
            continue
        key = C.norm_key(r[0].split(".")[0])
        vals = {}
        for h, v in zip(header[1:], r[1:]):
            m = RE_EXPERT.search(h)
            if m:
                vals[int(m.group(1))] = v.strip().upper()
        out[(cam, key)] = vals
    return out


def run(zpath: str, split: str, out: str, size: int = C.OUT_SIZE, limit: int | None = None,
        quiet: bool = False) -> Path:
    out = Path(out)
    (out / "chaksu" / "images").mkdir(parents=True, exist_ok=True)
    (out / "chaksu" / "labels").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    boxes: dict = {}
    img_rel: dict = {}
    src_name: dict = {}
    decisions: dict = {}
    stats = Counter()

    with zipfile.ZipFile(zpath) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        cls = {i.filename: classify(i.filename) for i in infos}
        images = [i for i in infos if cls[i.filename] and cls[i.filename][0] == "image"]
        if limit:
            per_cam = defaultdict(int)
            keep = []
            for i in images:
                cam = cls[i.filename][1]
                if per_cam[cam] < limit:
                    keep.append(i)
                    per_cam[cam] += 1
            images = keep
        # ---- pass 1: images
        for n, info in enumerate(images, 1):
            _, cam, key = cls[info.filename]
            uid = f"{split}_{cam}_{key}"
            if (cam, key) in boxes:
                stats["duplicate_image"] += 1
                continue
            im = C.open_image_bytes(z.read(info))
            small, box = C.process_image(im, size)
            rel = f"chaksu/images/{uid}.jpg"
            C.save_jpeg(small, out / rel)
            boxes[(cam, key)] = box
            img_rel[(cam, key)] = rel
            src_name[(cam, key)] = info.filename
            stats[f"images_{cam}"] += 1
            if not quiet and (n % 25 == 0 or n == len(images)):
                print(f"  [images] {n}/{len(images)}  {time.time()-t0:.0f}s", flush=True)
        # decisions (tiny)
        for info in infos:
            c = cls[info.filename]
            if c and c[0] == "decision":
                decisions.update(read_decisions(z.read(info), c[1]))
        # ---- pass 2: masks, grouped by image so memory stays small
        groups = defaultdict(list)
        for info in infos:
            c = cls[info.filename]
            if not c or c[0] != "mask":
                continue
            _, cam, key, e, kind = c
            k = (cam, key) if (cam, key) in boxes else (cam, C.strip_variant(key))
            if k not in boxes:
                if not limit:
                    stats["mask_without_image"] += 1
                continue
            groups[k].append((info, e, kind))
        rows = []
        for n, (cam, key) in enumerate(sorted(img_rel), 1):
            box = boxes[(cam, key)]
            ent = defaultdict(dict)
            for info, e, kind in groups.get((cam, key), []):
                raw = C.binarize(C.open_image_bytes(z.read(info)))
                if raw.shape != (box.orig_h, box.orig_w):
                    stats["mask_size_mismatch_resized"] += 1
                if kind in ent[e]:
                    stats["duplicate_mask"] += 1
                ent[e][kind + "_h_orig"] = C.vertical_extent(raw) * (box.orig_h / raw.shape[0])
                ent[e][kind] = C.mask_to_out(raw, box, size)
                stats[f"masks_{kind}"] += 1
            rows.append(make_row(out, split, cam, key, img_rel, src_name, boxes, ent, decisions, stats))
            if not quiet and (n % 25 == 0 or n == len(img_rel)):
                print(f"  [masks] {n}/{len(img_rel)} images  {time.time()-t0:.0f}s", flush=True)

    stats["rows"] = len(rows)
    man = out / f"manifest_chaksu_{split}.csv"
    write_rows(rows, man)
    print(f"Chaksu {split}: {dict(stats)} in {time.time()-t0:.0f}s -> {man}")
    return man


def make_row(out, split, cam, key, img_rel, src_name, boxes, ent, decisions, stats):
    uid = f"{split}_{cam}_{key}"
    row = {"dataset": "chaksu", "uid": uid, "official_split": split, "camera": cam,
           "image_key": key, "patient_id": f"chaksu_{split}_{cam}_{key}", "eye": "",
           "img_path": img_rel[(cam, key)], "source_member": src_name[(cam, key)],
           "fov_box": boxes[(cam, key)].to_json(), "n_experts": 0}
    cdrs, union = [], None
    for e in range(1, N_EXPERTS + 1):
        en = ent.get(e, {})
        lab_rel, cdr = "", float("nan")
        if "disc" in en and "cup" in en:
            lab = C.encode_label(en["disc"], en["cup"], en["disc"].shape)
            lab_rel = f"chaksu/labels/{uid}_e{e}.png"
            C.save_label(lab, out / lab_rel)
            # CDR from original-resolution heights (exact), not the resized mask
            dh, ch = en.get("disc_h_orig", 0), en.get("cup_h_orig", 0)
            cdr = ch / dh if dh > 0 else float("nan")
            row[f"cup_outside_disc_e{e}"] = round(
                float((en["cup"] & ~en["disc"]).sum()) / max(1, int(en["cup"].sum())), 4)
            union = en["disc"] if union is None else (union | en["disc"])
            row["n_experts"] += 1
        elif en:
            stats["expert_missing_disc_or_cup"] += 1
        row[f"label_e{e}"] = lab_rel
        row[f"cdr_e{e}"] = cdr
        if not np.isnan(cdr):
            cdrs.append(cdr)
    if cdrs:
        row.update(cdr_min=min(cdrs), cdr_max=max(cdrs), cdr_mean=float(np.mean(cdrs)),
                   cdr_median=float(np.median(cdrs)))
    if union is not None:
        cx, cy, dd = C.disc_centre(union)
        row.update(disc_cx=cx, disc_cy=cy, disc_diam=dd)
    dec = decisions.get((cam, key)) or decisions.get((cam, C.strip_variant(key))) or {}
    for e in range(1, N_EXPERTS + 1):
        row[f"decision_e{e}"] = dec.get(e, "")
    votes = [v for v in dec.values() if v]
    row["decision_majority"] = Counter(votes).most_common(1)[0][0] if votes else ""
    return row


def write_rows(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--split", choices=["train", "test"])
    ap.add_argument("--out", default="data")
    ap.add_argument("--size", type=int, default=C.OUT_SIZE)
    ap.add_argument("--limit", type=int, help="max images per camera (for a quick trial)")
    ap.add_argument("--list", action="store_true", help="only list what the zip holds")
    a = ap.parse_args(argv)
    if a.list:
        list_zip(a.zip)
        return
    if not a.split:
        ap.error("--split is required unless --list")
    run(a.zip, a.split, a.out, a.size, a.limit)


if __name__ == "__main__":
    sys.exit(main())
