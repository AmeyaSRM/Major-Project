"""Pictures and tables of what has been done, for the review (works without a GPU).

Everything is read from the Drive folder, so nothing is retrained. Used by the viewer
notebook (notebooks/steps/9_review_viewer.ipynb) and the last part of the master notebook.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from . import conformal
from .steps import CAMERAS, MODELS, Project

EXPERT_COLOURS = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231"]
CROP_FRAC = 0.40


def _show(df: pd.DataFrame):
    try:
        from IPython.display import display
        display(df)
    except ImportError:
        print(df.to_string(index=False))


def _manifests(p: Project) -> pd.DataFrame:
    dfs = []
    for name in ["manifest_chaksu_train.csv", "manifest_chaksu_test.csv", "manifest_papila.csv", "manifest_grape.csv"]:
        f = p.data / name
        if f.exists():
            dfs.append(pd.read_csv(f, low_memory=False))
    return pd.concat(dfs, ignore_index=True)


# ---------------------------------------------------------------- data
def dataset_overview(p: Project) -> pd.DataFrame:
    """How many photos of each dataset, camera and split went into the project."""
    df = _manifests(p)
    t = (df.assign(split=df.official_split.fillna("-"))
           .groupby(["dataset", "camera", "split"], dropna=False).size().rename("photos").reset_index())
    _show(t)
    return t


def _crop(img: np.ndarray, cx: float, cy: float, frac: float = CROP_FRAC):
    side = frac * img.shape[1]
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x0, y0 = max(0, x0), max(0, y0)
    return img[y0:y0 + int(side), x0:x0 + int(side)], (x0, y0, int(side))


def show_expert_outlines(p: Project, n: int = 4, dataset: str = "chaksu", seed: int = 0, uids=None):
    """Training photos as the doctors marked them: one colour per expert, solid = disc, dashed = cup."""
    df = _manifests(p)
    df = df[(df.dataset == dataset) & (df.n_experts > 0)]
    if uids is not None:
        df = df[df.uid.isin(uids)]
    else:
        # one photo from each camera first, then random ones
        picks = [g.sample(1, random_state=seed) for _, g in df.groupby("camera")]
        df = pd.concat(picks + [df.sample(max(0, n - len(picks)), random_state=seed + 1)]).head(n)
    fig, axes = plt.subplots(1, len(df), figsize=(4.2 * len(df), 4.6), squeeze=False)
    for ax, (_, r) in zip(axes[0], df.iterrows()):
        img = np.asarray(Image.open(p.data / r.img_path).convert("RGB"))
        crop, (x0, y0, side) = _crop(img, r.disc_cx, r.disc_cy)
        ax.imshow(crop)
        cdrs = []
        for e in range(1, 6):
            lp = r.get(f"label_e{e}", "")
            if not isinstance(lp, str) or not lp:
                continue
            lab = np.asarray(Image.open(p.data / lp))[y0:y0 + side, x0:x0 + side]
            col = EXPERT_COLOURS[e - 1]
            if (lab & 1).any():
                ax.contour((lab & 1) > 0, levels=[0.5], colors=[col], linewidths=1.2)
            if (lab & 2).any():
                ax.contour((lab & 2) > 0, levels=[0.5], colors=[col], linewidths=1.2, linestyles="dashed")
            cdrs.append(f"{r.get(f'cdr_e{e}', np.nan):.2f}")
        ax.set_title(f"{r.camera}, {r.uid}\nexpert CDRs: {' '.join(cdrs)}", fontsize=9)
        ax.axis("off")
    handles = [plt.Line2D([], [], color=c, label=f"expert {i + 1}") for i, c in enumerate(EXPERT_COLOURS)]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("What the experts marked (solid line = optic disc, dashed line = cup)")
    plt.tight_layout(rect=(0, 0.06, 1, 0.95))
    plt.show()


# ---------------------------------------------------------------- training
def read_log(run: Path) -> pd.DataFrame | None:
    """Read a training log. Validation numbers are always the last columns of a row, which also
    works for the few rows written by resumed runs before that was fixed."""
    f = Path(run) / "log.csv"
    if not f.exists():
        return None
    with open(f, newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        return None
    head = rows[0]
    val_cols = [c for c in head if c.startswith("val_")]
    out = []
    for r in rows[1:]:
        if not r:
            continue
        d = {"epoch": int(float(r[0])), "time_s": float(r[1])}
        d.update({c: float(v) for c, v in zip(val_cols, r[-len(val_cols):]) if v != ""})
        if len(r) == len(head):
            d.update({c: float(v) for c, v in zip(head, r) if c.startswith("train_") and v != ""})
        out.append(d)
    return pd.DataFrame(out)


def training_curves(p: Project):
    """Validation loss and CDR error per epoch for every model trained so far."""
    runs = [(f"{MODELS[v]}", p.runs / f"{v}_official") for v in MODELS]
    runs += [(f"camera test {v}, {c} left out", p.runs / f"loco_{v}" / c) for v in MODELS for c in CAMERAS]
    runs = [(name, r, read_log(r)) for name, r in runs]
    runs = [x for x in runs if x[2] is not None and len(x[2])]
    if not runs:
        print("No training logs in Drive yet.")
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, r, log in runs:
        style = "-" if "official" in str(r) else "--"
        a1.plot(log.epoch, log.val_loss, style, label=name)
        if "val_cdr_mae" in log:
            a2.plot(log.epoch, log.val_cdr_mae, style, label=name)
    a1.set(title="Validation loss (lower is better)", xlabel="epoch")
    a2.set(title="Validation CDR error vs the experts", xlabel="epoch", ylabel="mean absolute error")
    a1.legend(fontsize=8)
    plt.tight_layout()
    plt.show()
    t = pd.DataFrame([{"model": n, "epochs": int(l.epoch.max()) + 1,
                       "best val loss": round(l.val_loss.min(), 4),
                       "best epoch": int(l.epoch[l.val_loss.idxmin()]),
                       "finished": (r / "done.txt").exists()} for n, r, l in runs])
    _show(t)


# ---------------------------------------------------------------- results
def results_table(p: Project) -> pd.DataFrame:
    """The main numbers: segmentation quality, CDR error and how often the interval covers the experts."""
    rows = []
    for v in MODELS:
        r = p.runs / f"{v}_official"
        row = {"model": MODELS[v]}
        if (r / "eval_test.json").exists():
            e = json.loads((r / "eval_test.json").read_text())
            row.update({"disc Dice": round(e["mean_dice_disc"], 3), "cup Dice": round(e["mean_dice_cup"], 3),
                        "CDR error": round(e["mean_head_vs_mean_expert_cdr_mae"], 3),
                        "tracks expert disagreement (rho)": round(e["head_spread_vs_expert_spread_spearman"]["rho"], 2)})
        f = r / "preds.conformal.csv"
        if f.exists():
            c = pd.read_csv(f)
            g = c[(c.method == "range_scaled") & (c["mode"] == "global")].iloc[0]
            row.update({"coverage (target 90%)": f"{g.coverage:.1%}", "interval width": round(g.width, 3)})
        f = r / "preds_papila.conformal.csv"
        if f.exists():
            c = pd.read_csv(f)
            g = c[(c.method == "range_scaled") & (c["mode"] == "global")]
            if len(g):
                row["PAPILA coverage"] = f"{g.iloc[0].coverage:.1%}"
        rows.append(row)
    t = pd.DataFrame(rows)
    print("Chakshu official test set (336 photos)")
    _show(t)
    cam = []
    for v in MODELS:
        for c in CAMERAS:
            f = p.runs / f"loco_{v}" / c / "preds.conformal.csv"
            if f.exists():
                s = pd.read_csv(f)
                for mode in ["global", "mondrian"]:
                    g = s[(s.method == "range_scaled") & (s["mode"] == mode)]
                    if len(g):
                        cfg = p.runs / f"loco_{v}" / c / "config.json"
                        ep = json.loads(cfg.read_text()).get("epochs") if cfg.exists() else None
                        cam.append({"model": MODELS[v], "camera left out": c, "epochs": ep, "calibration": mode,
                                    "coverage": f"{g.iloc[0].coverage:.1%}", "width": round(g.iloc[0].width, 3)})
    if cam:
        print("\nCamera test: trained on two cameras, tested on the third")
        _show(pd.DataFrame(cam))
    return t


def interval_plot(p: Project, variant: str = "D", n: int = 80, seed: int = 0):
    """Test photos side by side: the experts' CDR range (grey) and the model's 90% interval (blue)."""
    f = p.runs / f"{variant}_official" / "preds.csv"
    if not f.exists():
        print("No predictions yet. Run the evaluation step first.")
        return
    df = pd.read_csv(f)
    cal, test = df[df.role == "calib"], df[df.role == "test"].reset_index(drop=True)
    lo, hi = conformal.calibrate(cal, test, "range_scaled", alpha=0.1, mode="global")
    test = test.assign(lo=np.clip(lo, 0, 1), hi=np.clip(hi, 0, 1))
    test["covered"] = (test.lo <= test.y_min) & (test.hi >= test.y_max)
    s = test.sample(min(n, len(test)), random_state=seed).sort_values("y_min").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(14, 4.5))
    x = np.arange(len(s))
    ax.vlines(x, s.lo, s.hi, color="#4363d8", lw=4, alpha=0.45, label="model's 90% interval")
    ax.vlines(x, s.y_min, s.y_max, color="black", lw=1.6, label="experts' range (lowest to highest CDR)")
    miss = ~s.covered
    ax.scatter(x[miss], s.y_max[miss] + 0.02, marker="v", color="#e6194b", s=18, label="interval missed an expert")
    ax.axhline(0.6, color="grey", ls=":", lw=1)
    ax.text(len(s) - 0.5, 0.61, "referral line 0.6", ha="right", fontsize=8, color="grey")
    ax.set(xlabel="test photos, sorted by the lowest expert CDR", ylabel="vertical CDR", ylim=(0, 1),
           title=f"{MODELS[variant]}: {test.covered.mean():.1%} of all {len(test)} test photos covered")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------- model on photos
def load_model(p: Project, variant: str = "D"):
    """Load the saved model, locator and calibration from Drive (the demo uses the same three files)."""
    from .inference import Pipeline
    r = p.runs / f"{variant}_official"
    if not (r / "best.pt").exists():
        print(f"The {MODELS[variant]} isn't trained yet, so there is nothing to load.")
        return None
    pipe = Pipeline(r / "best.pt", locator=p.runs / "locator" / "best.pt", calibration=r / "calibration.json")
    print(f"Loaded the {MODELS[variant]} from {r} (running on {pipe.device})")
    return pipe


def _draw_result(ax_model, ax_expert, res, row=None, data_root=None):
    from .inference import overlay
    if not res.ok or res.crop is None:
        ax_model.text(0.5, 0.5, res.message, ha="center", wrap=True)
        ax_model.axis("off")
        if ax_expert is not None:
            ax_expert.axis("off")
        return
    ax_model.imshow(overlay(res.crop, res.p_disc, res.p_cup))
    lo, hi = res.interval
    ax_model.set_title(f"model: CDR {lo:.2f} to {hi:.2f}\n{res.outcome}", fontsize=9)
    ax_model.axis("off")
    if ax_expert is None or row is None:
        return
    ax_expert.axis("off")
    ax_expert.imshow(res.crop)
    size = res.crop.shape[0]
    for e in range(1, 6):
        lp = row.get(f"label_e{e}", "")
        if isinstance(lp, str) and lp:
            lab = Image.open(Path(data_root) / lp)
            lab = np.asarray(lab.crop(res.box).resize((size, size), Image.NEAREST))
            col = EXPERT_COLOURS[e - 1]
            if (lab & 1).any():
                ax_expert.contour((lab & 1) > 0, levels=[0.5], colors=[col], linewidths=1)
            if (lab & 2).any():
                ax_expert.contour((lab & 2) > 0, levels=[0.5], colors=[col], linewidths=1, linestyles="dashed")
    ax_expert.set_title(f"experts: CDR {row.cdr_min:.2f} to {row.cdr_max:.2f}", fontsize=9)


def show_predictions(p: Project, pipe=None, n: int = 4, seed: int = 0, uids=None):
    """Run the saved model on test photos it never saw in training, next to what the experts marked."""
    pipe = pipe or load_model(p)
    if pipe is None:
        return
    df = pd.read_csv(p.data / "manifest_chaksu_test.csv", low_memory=False)
    df = df[df.n_experts > 0]
    if uids is not None:
        df = df[df.uid.isin(uids)]
    else:
        picks = [g.sample(1, random_state=seed) for _, g in df.groupby("camera")]
        df = pd.concat(picks + [df.sample(max(0, n - len(picks)), random_state=seed + 1)]).head(n)
    fig, axes = plt.subplots(2, len(df), figsize=(3.6 * len(df), 7.4), squeeze=False)
    for k, (_, r) in enumerate(df.iterrows()):
        res = pipe(Image.open(p.data / r.img_path), camera=r.camera)
        _draw_result(axes[0, k], axes[1, k], res, r, p.data)
        axes[0, k].set_title(f"{r.camera}, {r.uid}\n" + axes[0, k].get_title(), fontsize=9)
    fig.suptitle("Top: the model's five expert heads (green = disc, blue = cup). "
                 "Bottom: the five real experts (solid = disc, dashed = cup).", fontsize=10)
    plt.tight_layout()
    plt.show()


def try_photo(p: Project, path: str, pipe=None, camera: str | None = None):
    """Run the saved model on any fundus photo, e.g. one uploaded during the review."""
    pipe = pipe or load_model(p)
    if pipe is None:
        return None
    res = pipe(Image.open(path), camera=camera)
    fig, ax = plt.subplots(figsize=(5, 5.4))
    _draw_result(ax, None, res)
    plt.show()
    if res.ok:
        print(f"disc centre found by: {res.centre_source}, time {res.seconds:.1f} s")
        print("CDR of each head:", ", ".join(f"{c:.2f}" for c in res.head_cdr))
    return res
