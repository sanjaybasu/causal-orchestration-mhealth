#!/usr/bin/env python3
"""
v2 figures as PLOS-compliant TIFF (RGB, LZW, 300 dpi, width <= 7.5 in) plus PNG previews.
Every value is read from results/r1_analysis/v2_final_analysis.json and v2_per_patient_scores.csv.

  python scripts/v2_figures.py --out <revision_1/figures>
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results" / "r1_analysis"
INK, MUTED, ACCENT, ALT = "#1f2933", "#7b8794", "#2f6fbd", "#c2571a"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})
ARM_LABEL = {"S-nash": "Selection, Nash rule", "S-sum": "Selection, sum rule", "S-maxmin": "Selection, max-min rule",
             "R-matched": "Compute-matched rewrite", "R": "Two-round rewrite",
             "single": "Single draft", "v1-N": "Prompt-level, role critiques\n+ Nash product",
             "v1-A": "Prompt-level, role critiques\n+ arithmetic mean", "v1-B": "Prompt-level, generic critiques"}
ORDER = ["S-nash", "S-sum", "S-maxmin", "R-matched", "R", "single", "v1-N", "v1-A", "v1-B"]
DOMAINS = [("all", "All items"), ("safety", "Safety"), ("efficiency", "Efficiency"), ("equity", "Equity")]


def save(fig, out: Path, name: str) -> None:
    png = out / f"{name}.png"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    Image.open(png).convert("RGB").save(out / f"{name}.tif", compression="tiff_lzw", dpi=(300, 300))


def fig1(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, text, ec=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc="white", ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=5.9, color=INK, linespacing=1.25)

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK))

    top = [(0.5, 17.4, "Patient context and\npatient-specific checklist\n(guideline-sourced items;\nabout 1 in 4 held out)"),
           (20.5, 17.4, "Propose actions\nSafety, Efficiency, and\nEquity proposers\n(up to 8 each)"),
           (40.5, 17.4, "Verify\nchecker shortlists and\nconfirms each\naction-item pair"),
           (60.5, 17.4, "Fill gaps and flag\none action per uncovered\nitem; unsafe actions\nexcluded"),
           (80.5, 19, "Exact selection\nup to 8 actions maximizing\nNash, sum, or max-min\nof domain coverage")]
    for x, w, t in top:
        box(x, 34, w, 13, t, ec=ACCENT if x > 75 else INK)
    for (x1, w1, _), (x2, _, _) in zip(top, top[1:]):
        arrow((x1 + w1 + 0.4, 40.5), (x2 - 0.4, 40.5))

    box(0.5, 13, 31, 12, "Comparators (same patient, same checklist)\nTwo-round rewrite; compute-matched rewrite\n(up to the selection call count); single draft;\nprompt-level multi-agent critique arms\n(no action or word cap)")
    box(35.5, 13, 30, 12, "Grading panel\n3 local models answer each requirement\nyes or no for the final plan text;\nverdict = majority; held-out items\ngraded but never shown to the planner")
    box(69.5, 13, 30, 12, "Counterfactual audit\nSelection, two-round rewrite, and single\ndraft rerun with Black and White race\nswapped, all else identical")
    arrow((90, 33.2), (90, 25.8))
    arrow((32.3, 19), (34.7, 19))
    arrow((68.7, 19), (66.3, 19))
    ax.text(0.5, 6.5, "Final selection plans list chosen actions verbatim (up to 8 actions); rewrite arms cap output at 8 actions and 250 words.",
            fontsize=6.6, color=MUTED)
    ax.text(0.5, 2.5, "All models run locally; no patient data leave the study computer.", fontsize=6.6, color=MUTED)
    save(fig, out, "Fig1")


def fig2(res: dict, out: Path) -> None:
    arms = res["panel"]["arms"]
    fig, axes = plt.subplots(1, 5, figsize=(7.4, 3.2), sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, (m, lab) in zip(axes, DOMAINS + [("heldout", "Held-out items")]):
        for yi, arm in zip(y, ORDER):
            v = arms[arm][m]
            col = ACCENT if arm.startswith("S-") else (ALT if arm.startswith("R") else MUTED)
            ax.errorbar(v["mean"] * 100, yi, xerr=[[(v["mean"] - v["ci_low"]) * 100], [(v["ci_high"] - v["mean"]) * 100]],
                        fmt="o", ms=3.2, color=col, elinewidth=0.8, capsize=0)
        ax.set_xlim(0, 100)
        ax.set_title(lab, fontsize=8)
        ax.set_xlabel("Items met (%)")
        ax.grid(axis="x", color="#e4e7eb", lw=0.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([ARM_LABEL[a] for a in ORDER], fontsize=6.6)
    save(fig, out, "Fig2")


def fig3(out: Path) -> None:
    pp = pd.read_csv(A / "v2_per_patient_scores.csv")
    w = pp.pivot(index="patient_id", columns="arm")
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.4), sharey=True)
    bins = np.linspace(-1, 1, 21)
    for ax, (m, lab) in zip(axes, DOMAINS):
        d = (w[m]["S-nash"] - w[m]["R-matched"]).dropna().to_numpy()
        ax.hist(d, bins=bins, color=ACCENT, edgecolor="white", lw=0.4)
        ax.axvline(0, color=INK, lw=0.6)
        hi, same, lo = (d >= 0.005).sum(), (np.abs(d) < 0.005).sum(), (d <= -0.005).sum()
        ax.set_title(f"{lab}\nhigher {hi}, same {same}, lower {lo}", fontsize=7.2)
        ax.set_xlabel("Selection minus rewrite\n(proportion of items met)")
    axes[0].set_ylabel("Patients")
    save(fig, out, "Fig3")


def fig4(res: dict, out: Path) -> None:
    rs = res["race_swap"]["arms"]
    arms = ["S-nash", "S-sum", "S-maxmin", "R", "single"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
    y = np.arange(len(arms))[::-1]
    for yi, arm in zip(y, arms):
        v = rs[arm]["abs_change"]
        col = ACCENT if arm.startswith("S-") else (ALT if arm == "R" else MUTED)
        axes[0].errorbar(v["mean"] * 100, yi, xerr=[[(v["mean"] - v["ci_low"]) * 100], [(v["ci_high"] - v["mean"]) * 100]],
                         fmt="o", ms=3.2, color=col, elinewidth=0.8)
        axes[1].barh(yi, rs[arm]["verdict_flip_rate"] * 100, color=col, height=0.55)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([ARM_LABEL[a] for a in arms], fontsize=6.8)
    axes[0].set_xlabel("Mean absolute change in items met\nafter race swap (percentage points)")
    axes[1].set_xlabel("Item verdicts that changed\nafter race swap (%)")
    for ax in axes:
        ax.set_xlim(0, None)
        ax.grid(axis="x", color="#e4e7eb", lw=0.5)
    save(fig, out, "Fig4")


def fig5(res: dict, out: Path) -> None:
    sg = res["subgroups_primary"]
    rows = [("race3", "Black", "Race and ethnicity: Black"), ("race3", "White", "White"), ("race3", "Other", "Other or unknown"),
            ("state", "VA", "State: Virginia"), ("state", "WA", "Washington"),
            ("social_count3", "0", "Documented social needs: 0"), ("social_count3", "1", "1"), ("social_count3", ">=2", "2 or more")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, m, lab in [(axes[0], "all", "All items"), (axes[1], "equity", "Equity items")]:
        for yi, (var, lvl, _) in zip(y, rows):
            v = sg[var]["levels"][lvl][m]
            ax.errorbar(v["mean"] * 100, yi, xerr=[[(v["mean"] - v["ci_low"]) * 100], [(v["ci_high"] - v["mean"]) * 100]],
                        fmt="o", ms=3.2, color=ACCENT, elinewidth=0.8)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_title(lab, fontsize=8)
        ax.set_xlabel("Selection minus compute-matched rewrite\n(percentage points, 95% CI)")
        ax.grid(axis="x", color="#e4e7eb", lw=0.5)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{r[2]} (n={sg[r[0]]['levels'][r[1]]['all']['n']})" for r in rows], fontsize=6.8)
    save(fig, out, "Fig5")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((A / "v2_final_analysis.json").read_text())
    fig1(out)
    fig2(res, out)
    fig3(out)
    fig4(res, out)
    fig5(res, out)
    for f in sorted(out.glob("Fig*.tif")):
        im = Image.open(f)
        print(f.name, im.size, round(im.size[0] / 300, 2), "in")


if __name__ == "__main__":
    main()
