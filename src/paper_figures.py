"""
Figures for the degradation-study manuscript, from the analysis outputs only.

    python src/paper_figures.py --out <dir>

Fig 1  mean change from dose 0 in T (tau 0.5), A and K per family and dose (95% bootstrap)
Fig 2  within-source K-T level association at dose 0 and every dose (exploratory, 95% bootstrap)
Fig 3  N1 change in T per colour source and angle (exploratory, 95% bootstrap)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

A = Path("results/study/analysis")
FAM = {"B": "blur", "C": "contrast", "R": "resolution", "X": "texture noise", "I": "illumination",
       "N1": "chroma rotation", "N2": "JPEG"}
COL = {"B": "#1f77b4", "C": "#d62728", "R": "#9467bd", "X": "#2ca02c", "I": "#ff7f0e",
       "N1": "#8c564b", "N2": "#7f7f7f"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig1(out):
    d = pd.read_csv(A / "per_dose_changes.csv")
    meas = [("T0.5", "Change in missed length fraction T"), ("A", "Change in predicted area A"),
            ("K", "Change in false calls K (per Mpx)")]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for ax, (m, lab) in zip(axs, meas):
        for f in FAM:
            g = d[(d.family == f) & (d.measure == m)].sort_values("dose_index")
            x = np.r_[0, g.dose_index.values]
            y = np.r_[0, g.mean_change.values]
            lo = np.r_[0, g.ci_lo.values]
            hi = np.r_[0, g.ci_hi.values]
            ax.plot(x, y, "-o", ms=3, color=COL[f], label=FAM[f], lw=1.3)
            ax.fill_between(x, lo, hi, color=COL[f], alpha=0.12, lw=0)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xlabel("Dose index (0 = undegraded)")
        ax.set_title(lab, fontsize=9)
        ax.set_xticks(range(6))
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    save(fig, out, "Figure_1")


def fig2(out):
    p3 = json.loads((A / "exploratory_post2.json").read_text())["P3"]
    d0 = json.loads((A / "exploratory_post.json").read_text())["D0"]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    off = {"B": -0.16, "C": -0.08, "R": 0.0, "X": 0.08, "I": 0.16}
    ax.errorbar([0], [d0["rho"]], yerr=[[d0["rho"] - d0["ci95"][0]], [d0["ci95"][1] - d0["rho"]]],
                fmt="s", color="black", ms=4, capsize=2, label="undegraded")
    for f in off:
        ks = np.arange(1, 6)
        r = np.array([p3[f"{f}{k}"]["rho"] for k in ks])
        lo = np.array([p3[f"{f}{k}"]["ci95"][0] for k in ks])
        hi = np.array([p3[f"{f}{k}"]["ci95"][1] for k in ks])
        ax.errorbar(ks + off[f], r, yerr=[r - lo, hi - r], fmt="-o", ms=3, lw=1.1, capsize=1.5,
                    color=COL[f], label=FAM[f])
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(6))
    ax.set_xlabel("Dose index")
    ax.set_ylabel("Within-source Spearman, K vs T")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left")
    fig.tight_layout()
    save(fig, out, "Figure_2")


def fig3(out):
    p8 = json.loads((A / "exploratory_post3.json").read_text())["P8"]
    srcs = ["Masonry", "Ceramic", "Crack500", "DeepCrack", "Volker", "CFD"]
    angs = [30, 60, 90, 135, 180]
    cmap = plt.get_cmap("tab10")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.3), gridspec_kw={"width_ratios": [1, 1.4]})
    for ax, sel in ((a1, ["Masonry"]), (a2, srcs[1:])):
        for i, s in enumerate(sel):
            m = np.array([p8[f"{s} {a}"]["mean"] for a in angs])
            lo = np.array([p8[f"{s} {a}"]["ci95"][0] for a in angs])
            hi = np.array([p8[f"{s} {a}"]["ci95"][1] for a in angs])
            c = cmap(srcs.index(s))
            ax.plot(angs, m, "-o", ms=3, color=c, label=s)
            ax.fill_between(angs, lo, hi, color=c, alpha=0.12, lw=0)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(angs)
        ax.set_xlabel("Rotation of the a*b* plane (degrees)")
        ax.legend(frameon=False, fontsize=7.5)
    a1.set_ylabel("Change in T from dose 0")
    fig.tight_layout()
    save(fig, out, "Figure_3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig1(a.out)
    fig2(a.out)
    fig3(a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
