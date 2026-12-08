"""Figures for the paper, drawn at print size (no scaling in LaTeX) with fonts >= 8 pt and the
Okabe-Ito colour-blind-safe palette; markers and line styles differ so panels read in grayscale.

Fig. 1 (0.9 column = 3.15 in): AUROC per modality set, random awakenings vs held-out labs,
       within-stage held-out-lab AUROC, and lab-identification accuracy.
Fig. 2 (text width = 7.16 in): (a) gates at eps = 0.1; (b) per-site detector vs base rate;
       (c, d) semi-synthetic marker: wrong-trigger rate and recall.
Usage: python scripts/make_mm_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = [RES / "figures", ROOT / "paper/figures"]
FS = 8
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "legend.fontsize": FS, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "font.family": "DejaVu Sans"})
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#777777"}
TAG = "mm_late_all_stage"


def fig1():
    t = pd.read_csv(RES / "mm_transfer.csv", index_col=0)
    order = [("Stage", "Stage only"), ("EEG central/frontal", "EEG cent./front."),
             ("EEG posterior", "EEG posterior"), ("EOG", "EOG"), ("EMG", "Chin EMG"),
             ("PSG early fusion", "PSG, early"), ("PSG + stage", "PSG+stage, early"),
             ("PSG late fusion", "PSG, late"), ("PSG + stage, late", "PSG+stage, late")]
    fig, ax = plt.subplots(figsize=(3.15, 2.55))
    for i, (k, name) in enumerate(order[::-1]):
        r = t.loc[k]
        ax.plot([r.lab, r.random], [i, i], color="#bbbbbb", lw=1.2, zorder=1)
        ax.scatter(r.random, i, s=16, facecolor="white", edgecolor=OI["blue"], lw=1, zorder=2,
                   label="Random" if i == 0 else None)
        ax.scatter(r.lab, i, s=16, marker="s", color=OI["verm"], zorder=3, label="Held-out lab" if i == 0 else None)
        if not np.isnan(r.lab_within_stage):
            ax.scatter(r.lab_within_stage, i, s=16, marker="x", color=OI["black"], lw=1, zorder=3,
                       label="Within stage" if i == 0 else None)
        lid = f"{r.lab_id_bacc:.2f}" if not np.isnan(r.lab_id_bacc) else "n/a"
        ax.text(0.86, i, lid, va="center", ha="right", color=OI["purple"])
    ax.text(0.86, len(order) - 0.25, "lab ID", ha="right", color=OI["purple"])
    ax.axvline(0.5, color="k", lw=0.5, ls=":")
    ax.set_yticks(range(len(order)), [n for _, n in order[::-1]])
    ax.set_xlim(0.40, 0.87)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7])
    ax.set_ylim(-0.6, len(order) + 0.1)
    ax.set_xlabel("AUROC")
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="upper center", handlelength=0.8,
               columnspacing=0.6, handletextpad=0.3, borderaxespad=0.1)
    fig.subplots_adjust(left=0.36, right=0.99, top=0.88, bottom=0.17)
    for o in OUT:
        fig.savefig(o / "mm_fig1_modalities.pdf")


GROUP = {"other": ("Other-lab", OI["verm"], "o"), "free": ("Label-free", OI["purple"], "D"),
         "local": ("Local labels", OI["blue"], "s"), "online": ("Feedback", OI["green"], "*"),
         "ref": ("No abstention", OI["grey"], "x")}
SHOW = {"other|SCP": ("SCP", (-3, 5)), "other|CS": ("CS", (-3, 4)), "other|Threshold": ("Thr", (3, -9)),
        "free|wSCP": ("wSCP", (-3, -9)), "local|Prior-only": ("Prior", (-3, -9)), "local|Platt": ("Platt", (3, -10)),
        "local|SCP": ("SCP", (4, 3)),
        "online|Feedback": ("FB-cold", (60, -28)), "online|Feedback+local": ("FB+local", (3, -9)),
        "ref|Always": ("Always", (-3, 4))}


def fig2(eps=0.1):
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.25, 1, 1, 1]})
    s = pd.read_csv(RES / f"rev_{TAG}_summary.csv")
    s["base"] = s.policy.str.split("@").str[0]
    s = s[(s.policy.str.endswith(f"@{eps}") | ~s.policy.str.contains("@")) & s.base.isin(SHOW)]
    ax = axes[0]
    for g, (lab, col, mk) in GROUP.items():
        q = s[s.base.str.startswith(g + "|")]
        if not len(q):
            continue
        ax.errorbar(q.act_rate, q.wrong, yerr=[q.wrong - q.wrong_lo, q.wrong_hi - q.wrong], fmt=mk,
                    ms=6 if mk == "*" else 4, color=col, elinewidth=0.7, capsize=1.5, label=lab)
        for _, r in q.iterrows():
            name, (dx, dy) = SHOW[r.base]
            arrow = {"arrowstyle": "-", "color": col, "lw": 0.6} if abs(dx) > 20 else None
            ax.annotate(name, (r.act_rate, r.wrong), xytext=(dx, dy), textcoords="offset points",
                        color=col, ha="right" if dx < 0 else "left", fontsize=FS, arrowprops=arrow)
    ax.axhline(eps, color="k", lw=0.7, ls="--")
    ax.set_xlabel("Share acted on")
    ax.set_ylabel("Wrong-trigger rate")
    ax.set_xlim(-0.05, 1.12)
    ax.set_xticks([0, 0.5, 1])
    ax.set_title("(a) Gates", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, handlelength=1,
              columnspacing=0.6, handletextpad=0.3)

    m = pd.read_csv(RES / f"site_{TAG}_matched_perlab.csv")
    cache = pd.read_parquet(ROOT / "data/cache/features_mm_w30.parquet", columns=["lab", "label"])
    nodream = 1 - cache.groupby("lab").label.mean()  # whole-lab rate, as in Table I
    ax = axes[1]
    for lab, col, mk, ls in [("Noreika", OI["green"], "o", "-"), ("Wamsley", OI["blue"], "s", "--"),
                             ("DeGennaro", OI["verm"], "^", "-.")]:
        q = m[m.lab == lab]
        ax.plot(q.rate, q.wrong, marker=mk, ls=ls, color=col, ms=3, lw=1, label=lab.replace("DeGennaro", "De Gennaro"))
        ax.fill_between(q.rate, q.lo, q.hi, color=col, alpha=0.12, lw=0)
        ax.axhline(nodream[lab], color=col, lw=0.8, ls=":")
    ax.axhline(eps, color="k", lw=0.7, ls="--")
    ax.set_xlabel("Share of site acted on")
    ax.set_ylabel("Wrong-trigger rate")
    ax.set_xticks([0.2, 0.6, 1.0])
    ax.set_title("(b) Per site", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1, handlelength=1.8)

    y = pd.read_csv(RES / "synth_summary.csv")
    yv = pd.read_csv(RES / "synth_summary_vary.csv")
    lines = [("local|Prior-only@0.1", "Prior-only", OI["grey"], "o", "--"),
             ("local|Platt@0.1", "Local Platt", OI["sky"], "^", "-"),
             ("local|SCP@0.1", "Local SCP", OI["blue"], "s", "-"),
             ("other|SCP@0.1", "Other-lab SCP", OI["verm"], "D", "-"),
             ("online|Feedback@0.1", "FB-cold", OI["orange"], "v", "-."),
             ("online|Feedback+local@0.1", "FB+local", OI["green"], "*", "-")]
    for k, (col_, ttl, lab) in enumerate([("wrong", "(c) Synthetic: error", "Wrong-trigger rate"),
                                          ("recall", "(d) Synthetic: recall", "Dream recall")]):
        ax = axes[2 + k]
        for pol, name, col, mk, ls in lines:
            q = y[y.policy == pol].sort_values("within_stage_auc")
            ax.plot(q.within_stage_auc, q[col_], marker=mk, ls=ls, color=col, ms=3.5, lw=1, label=name)
        q = yv[yv.policy == "local|Platt@0.1"].sort_values("within_stage_auc")
        ax.plot(q.within_stage_auc, q[col_], ":", color=OI["sky"], lw=1.4, label="Platt, lab-varying")
        if col_ == "wrong":
            ax.axhline(eps, color="k", lw=0.7, ls="--")
        ax.axvline(0.555, color="#999999", lw=0.7, ls=":")
        ax.set_xlabel("Within-stage AUROC")
        ax.set_ylabel(lab)
        ax.set_xticks([0.6, 0.7, 0.8])
        ax.set_title(ttl, loc="left")
    axes[2].legend(loc="upper center", bbox_to_anchor=(1.15, -0.27), ncol=3, handlelength=1.8,
                   columnspacing=0.8, handletextpad=0.4)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.42, wspace=0.55)
    for o in OUT:
        fig.savefig(o / "mm_fig2_gates.pdf")


if __name__ == "__main__":
    fig1()
    fig2()
