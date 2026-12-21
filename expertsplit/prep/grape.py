"""GRAPE (fundus photos + visual fields, CC0) -> small images + per-visit table.

GRAPE ships as RAR archives. Extract them first (Colab: `unrar x`, Windows: 7-Zip), then:

    python -m expertsplit.prep.grape --cfp CFPs/ --json json/ --roi "ROI images/" \
        --xlsx "VF and clinical information.xlsx" --out data/

Outputs
  grape/images/<cfp>.jpg            FOV-square photo, same format as Chaksu/PAPILA
  grape/labels/<cfp>_e1.png         disc/cup from the GRAPE outline json (when it parses)
  manifest_grape.csv                one row per visit that has a photo
  grape_vf_points.csv               the 61 visual-field thresholds per visit (-1 = blind spot)

The visual-field summary used downstream is mean sensitivity (dB) over the valid points,
because the sheet's "MD" column sits under "Progression Status" and is a 0/1 flag, not
mean deviation.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import common as C
from .chaksu import write_rows

N_VF = 61


def parse_sheet(xlsx: str):
    base = pd.read_excel(xlsx, "Baseline", header=None)
    fu = pd.read_excel(xlsx, "Follow-up", header=None)
    # Baseline: columns fixed by position (two header rows)
    b = base.iloc[2:].reset_index(drop=True)
    demo = {}
    for _, r in b.iterrows():
        if pd.isna(r.iloc[0]):
            continue
        key = (int(r.iloc[0]), str(r.iloc[1]).strip())
        demo[key] = {"age": r.iloc[2], "gender": r.iloc[3], "iop_baseline": r.iloc[4], "cct": r.iloc[5],
                     "total_visits": r.iloc[6], "prog_plr2": r.iloc[7], "prog_plr3": r.iloc[8],
                     "prog_md": r.iloc[9], "glaucoma_category": r.iloc[10],
                     "rnfl_mean": r.iloc[11], "rnfl_s": r.iloc[12], "rnfl_n": r.iloc[13],
                     "rnfl_i": r.iloc[14], "rnfl_t": r.iloc[15]}
    f = fu.iloc[2:].reset_index(drop=True)
    visits = []
    for _, r in f.iterrows():
        if pd.isna(r.iloc[0]):
            continue
        vf = pd.to_numeric(r.iloc[8:8 + N_VF], errors="coerce").to_numpy(float)
        valid = vf[vf >= 0]
        visits.append({"subject": int(r.iloc[0]), "eye": str(r.iloc[1]).strip(), "visit": int(r.iloc[2]),
                       "interval_years": float(r.iloc[3]) if pd.notna(r.iloc[3]) else np.nan,
                       "iop": r.iloc[4], "cfp": str(r.iloc[5]).strip() if pd.notna(r.iloc[5]) else "",
                       "device": str(r.iloc[6]).strip(), "resolution": str(r.iloc[7]).strip(),
                       "vf": vf, "vf_ms": float(valid.mean()) if len(valid) else np.nan,
                       "vf_n_valid": int(len(valid))})
    return demo, visits


def _collect_points(obj, want):
    """Find point lists for 'disc' or 'cup' in a labelme-like or ad-hoc json."""
    names = {"disc": ("od", "disc", "disk", "optic disc", "optic_disc"),
             "cup": ("oc", "cup", "optic cup", "optic_cup")}[want]
    if isinstance(obj, dict):
        if "shapes" in obj:
            for s in obj["shapes"]:
                if str(s.get("label", "")).strip().lower() in names:
                    return np.asarray(s.get("points", []), float)
        for k, v in obj.items():
            if str(k).strip().lower() in names and isinstance(v, list):
                arr = np.asarray(v, float)
                if arr.ndim == 2 and arr.shape[1] == 2:
                    return arr
        for v in obj.values():
            r = _collect_points(v, want)
            if r is not None:
                return r
    if isinstance(obj, list):
        for v in obj:
            r = _collect_points(v, want)
            if r is not None:
                return r
    return None


def run(cfp_dir, json_dir, roi_dir, xlsx, out, size=C.OUT_SIZE, limit=None):
    t0 = time.time()
    out = Path(out)
    (out / "grape" / "images").mkdir(parents=True, exist_ok=True)
    (out / "grape" / "labels").mkdir(parents=True, exist_ok=True)
    demo, visits = parse_sheet(xlsx)
    def is_roi(p):  # ROI crops may share file names with the full photos
        return any("roi" in part.lower() for part in p.parts)
    cfps = {p.name.lower(): p for p in Path(cfp_dir).rglob("*") if p.suffix.lower() in C.IMG_EXT and not is_roi(p)}
    jsons = {p.stem.lower(): p for p in Path(json_dir).rglob("*.json")} if json_dir else {}
    same = roi_dir and Path(roi_dir).resolve() == Path(cfp_dir).resolve()
    rois = {p.stem.lower(): p for p in Path(roi_dir).rglob("*")
            if p.suffix.lower() in C.IMG_EXT and (is_roi(p) or not same)} if roi_dir else {}
    stats = Counter()
    rows, vf_rows = [], []
    done = 0
    for v in visits:
        if v["device"] == "/" or not v["cfp"]:
            stats["visit_without_photo"] += 1
            continue
        p = cfps.get(v["cfp"].lower())
        stem = v["cfp"].rsplit(".", 1)[0].lower()
        uid = f"grape_{stem}"
        row = {"dataset": "grape", "uid": uid, "official_split": "grape", "camera": v["device"],
               "image_key": stem, "patient_id": f"grape_{v['subject']}", "eye": v["eye"],
               "visit": v["visit"], "interval_years": v["interval_years"], "iop": v["iop"],
               "vf_ms": v["vf_ms"], "vf_n_valid": v["vf_n_valid"], "img_path": "", "n_experts": 0,
               "label_e1": "", "cdr_e1": np.nan, "roi_path": ""}
        row.update(demo.get((v["subject"], v["eye"]), {}))
        vf_rows.append({"uid": uid, **{f"p{i}": v["vf"][i] for i in range(N_VF)}})
        if p is None:
            stats["photo_file_missing"] += 1
            rows.append(row)
            continue
        if limit and done >= limit:
            continue
        im = Image.open(p)
        im.load()
        small, box = C.process_image(im, size)
        rel = f"grape/images/{uid}.jpg"
        C.save_jpeg(small, out / rel)
        row.update(img_path=rel, fov_box=box.to_json(), source_member=str(p.name))
        stats["photos"] += 1
        j = jsons.get(stem)
        if j is not None:
            try:
                obj = json.loads(j.read_text(encoding="utf-8", errors="replace"))
                dp, cp = _collect_points(obj, "disc"), _collect_points(obj, "cup")
                if dp is not None and cp is not None and len(dp) >= 3 and len(cp) >= 3:
                    dfull = C.polygon_mask(dp, box.orig_w, box.orig_h)
                    cfull = C.polygon_mask(cp, box.orig_w, box.orig_h)
                    d, c = C.mask_to_out(dfull, box, size), C.mask_to_out(cfull, box, size)
                    lab_rel = f"grape/labels/{uid}_e1.png"
                    C.save_label(C.encode_label(d, c, d.shape), out / lab_rel)
                    cx, cy, dd = C.disc_centre(d)
                    row.update(label_e1=lab_rel, cdr_e1=C.vertical_cdr(dfull, cfull), n_experts=1,
                               disc_cx=cx, disc_cy=cy, disc_diam=dd)
                    stats["outlines_parsed"] += 1
                else:
                    stats["outline_json_unrecognised"] += 1
            except Exception as e:  # keep going; report at the end
                stats["outline_json_error"] += 1
                print("  json error", j.name, e)
        r = rois.get(stem)
        if r is not None:
            rim = Image.open(r).convert("RGB")
            rrel = f"grape/roi/{uid}.jpg"
            (out / "grape" / "roi").mkdir(exist_ok=True)
            C.save_jpeg(rim.resize((512, 512), Image.LANCZOS), out / rrel)
            row["roi_path"] = rrel
            stats["roi_images"] += 1
        rows.append(row)
        done += 1
    write_rows(rows, out / "manifest_grape.csv")
    write_rows(vf_rows, out / "grape_vf_points.csv")
    print(f"GRAPE: {dict(stats)}; {len(rows)} visits with photo in {time.time()-t0:.0f}s")
    return out / "manifest_grape.csv"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfp", required=True)
    ap.add_argument("--json")
    ap.add_argument("--roi")
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--size", type=int, default=C.OUT_SIZE)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    run(a.cfp, a.json, a.roi, a.xlsx, a.out, a.size, a.limit)


if __name__ == "__main__":
    main()
