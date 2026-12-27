"""Collect the numbers from finished runs into one report (for the paper and the test cases).

    python -m expertsplit.summarize --runs runs --out runs/results_summary.md

Looks for: <run>/eval_test.json, <run>/preds.conformal.csv, <run>/preds_papila.conformal.csv,
<loco run>/summary.csv, locator/done.txt. Missing pieces are skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

MAIN = [("consensus", "global"), ("raw_heads", "none"), ("range_abs", "global"), ("range_scaled", "global"),
        ("cqr", "global"), ("range_scaled", "mondrian"), ("range_scaled", "weighted")]


def f3(v):
    return "n/a" if v is None or v != v else f"{v:.3f}"


def fmt_cov(r):
    ci = json.loads(r.coverage_ci) if isinstance(r.coverage_ci, str) else r.coverage_ci
    return f"{r.coverage:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def table(df, title):
    lines = [f"\n### {title}\n", "| Method | Calibration | n | Coverage of expert range [95% CI] | Mean width | "
             "Coverage, top-third disagreement | No disc found |",
             "|---|---|---|---|---|---|---|"]
    for m, mode in MAIN:
        r = df[(df.method == m) & (df["mode"] == mode)]
        if len(r):
            r = r.iloc[0]
            hd = r.get("coverage_high_disagreement", float("nan"))
            ni = r.get("no_interval", float("nan"))
            lines.append(f"| {m} | {mode} | {int(r.n)} | {fmt_cov(r)} | {f3(r.width)} | {f3(hd)} | "
                         f"{'n/a' if ni != ni else int(ni)} |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/results_summary.md")
    a = ap.parse_args(argv)
    R = Path(a.runs)
    L = ["# ExpertSplit results", "", "Target coverage 0.90 (alpha = 0.1). Coverage = share of test eyes whose whole "
         "five-expert CDR range lies inside the interval. Widths are in CDR units. A photo where no optic disc "
         "was found gets no interval: it counts as a miss for coverage, and widths average over the other photos "
         "(the last column gives how many)."]
    loc = R / "locator" / "done.txt"
    if loc.exists():
        L.append(f"\nDisc locator: {loc.read_text().strip()} (validation).")
    for run in sorted(p for p in R.iterdir() if p.is_dir() and (p / "eval_test.json").exists()):
        e = json.load(open(run / "eval_test.json"))
        L.append(f"\n## {run.name}\n")
        L.append(f"Test images: {e['n_images']}. Mean Dice disc {e['mean_dice_disc']:.3f}, cup {e['mean_dice_cup']:.3f}. "
                 f"Mean-head vs mean-expert CDR error {e['mean_head_vs_mean_expert_cdr_mae']:.3f}.")
        sp = e.get("head_spread_vs_expert_spread_spearman")
        if sp:
            L.append(f"Head spread vs expert spread: Spearman rho {sp['rho']:.3f} (p = {sp['p']:.3g}).")
        L += ["", "| Expert | Dice disc | Dice cup | CDR error |", "|---|---|---|---|"]
        for k, v in e["per_expert"].items():
            if v["dice_disc"] is not None:
                L.append(f"| {k} | {f3(v['dice_disc'])} | {f3(v['dice_cup'])} | {f3(v['cdr_mae'])} |")
        for f, title in (("preds.conformal.csv", "Chákṣu official test"), ("preds_papila.conformal.csv", "PAPILA (external, two experts)")):
            if (run / f).exists():
                L += table(pd.read_csv(run / f), title)
    for loco in sorted(p for p in R.iterdir() if p.is_dir() and (p / "summary.csv").exists()):
        s = pd.read_csv(loco / "summary.csv")
        L.append(f"\n## Leave-one-camera-out: {loco.name}")
        for cam, g in s.groupby("held_out_camera"):
            L += table(g, f"Held-out camera: {cam}")
    text = "\n".join(L) + "\n"
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
