"""Figures for the multimodal paper.

Fig. 1 (column): AUROC per modality set under random awakenings vs held-out labs, with the
       within-stage held-out-lab AUROC and lab-identification accuracy.
Fig. 2 (full width): (a) every gate at eps = 0.1 (late-fusion PSG + stage detector);
       (b) matched act rate: detector + local Platt vs local prior ranking;
       (c, d) semi-synthetic marker: wrong-trigger rate and recall against the detector's
       within-stage held-out-lab AUROC.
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
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "pdf.fonttype": 42})
TAG = "mm_late_all_stage"


def fig1():
    t = pd.read_csv(RES / "mm_transfer.csv", index_col=0)
    order = [("Stage", "Stage only"), ("EEG central/frontal", "EEG central/frontal"),
             ("EEG posterior", "EEG posterior"), ("EOG", "EOG"), ("EMG", "EMG (chin)"),
             ("PSG early fusion", "PSG, early fusion"), ("PSG + stage", "PSG + stage, early"),
             ("PSG late fusion", "PSG, late fusion"), ("PSG + stage, late", "PSG + stage, late")]
    fig, ax = plt.subplots(figsize=(3.4, 1.95))
    for i, (k, name) in enumerate(order[::-1]):
        r = t.loc[k]
        ax.plot([r.lab, r.random], [i, i], color="#bbbbbb", lw=1.2, zorder=1)
        ax.scatter(r.random, i, s=14, facecolor="white", edgecolor="#1f5fa8", lw=0.9, zorder=2,
                   label="Random awakenings" if i == 0 else None)
        ax.scatter(r.lab, i, s=14, color="#c2571a", zorder=3, label="Held-out labs" if i == 0 else None)
        if not np.isnan(r.lab_within_stage):
            ax.scatter(r.lab_within_stage, i, s=12, marker="x", color="#555555", lw=0.8, zorder=3,
                       label="Held-out labs, within stage" if i == 0 else None)
        lid = f"{r.lab_id_bacc:.2f}" if not np.isnan(r.lab_id_bacc) else "n/a"
        ax.text(0.80, i, lid, va="center", ha="right", fontsize=6, color="#7b5ea7")
    ax.text(0.80, len(order) - 0.3, "lab ID", ha="right", fontsize=6, color="#7b5ea7")
    ax.axvline(0.5, color="k", lw=0.5, ls=":")
    ax.set_yticks(range(len(order)), [n for _, n in order[::-1]])
    ax.set_xlim(0.40, 0.81)
    ax.set_ylim(-0.6, len(order) - 0.1)
    ax.set_xlabel("AUROC (dream vs no dream)")
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, fontsize=5.5, loc="upper center",
               handlelength=1, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for o in OUT:
        fig.savefig(o / "mm_fig1_modalities.pdf")


GROUP = {"other": ("Other-lab cal.", "#c2571a", "o"), "free": ("Label-free adapt.", "#7b5ea7", "D"),
         "local": ("Local labels", "#1f5fa8", "s"), "online": ("Closed-loop feedback", "#2a9d55", "*"),
         "ref": ("No abstention", "#555555", "x")}
SHORT = {"SCP": "SCP", "Threshold": "Thr", "CS": "CS", "wSCP": "wSCP", "Prior EM": "EM",
         "Prior-only": "Prior", "Platt": "Platt", "Retrain+SCP": "Re+SCP", "Always": "Always",
         "Argmax": "Argmax", "Feedback": "FB-cold", "Feedback+local": "FB+loc", "LORD": "LORD"}
OFF = {"Prior": (-3, -5), "Platt": (3, -5), "SCP": (3, -1), "FB+loc": (3, -5), "FB": (-3, -6),
       "Re+SCP": (-3, 3), "EM": (-3, 3), "CS": (-3, 2), "Thr": (3, -2), "wSCP": (-3, -4), "LORD": (-3, 2),
       "Always": (-3, 3), "Argmax": (3, -2)}
SHOW = ["other|SCP", "other|CS", "other|Threshold", "other|LORD", "free|wSCP", "free|Prior EM",
        "local|Prior-only", "local|Platt", "local|SCP", "local|CS", "local|Retrain+SCP",
        "online|Feedback", "online|Feedback+local", "ref|Always", "ref|Argmax"]


def fig2(eps=0.1):
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1.35, 1, 1, 1]})
    s = pd.read_csv(RES / f"rev_{TAG}_summary.csv")
    s["base"] = s.policy.str.split("@").str[0]
    s = s[(s.policy.str.endswith(f"@{eps}") | ~s.policy.str.contains("@")) & s.base.isin(SHOW)]
    ax = axes[0]
    for g, (lab, col, mk) in GROUP.items():
        q = s[s.base.str.startswith(g + "|")]
        ax.errorbar(q.act_rate, q.wrong, yerr=[q.wrong - q.wrong_lo, q.wrong_hi - q.wrong], fmt=mk,
                    ms=4 if mk == "*" else 3, color=col, elinewidth=0.6, capsize=1.2, label=lab)
        for _, r in q.iterrows():
            name = SHORT.get(r.base.split("|")[1], "")
            dx, dy = OFF.get(name, (3, 1))
            ax.annotate(name, (r.act_rate, r.wrong), xytext=(dx, dy), textcoords="offset points",
                        fontsize=5, color=col, ha="right" if dx < 0 else "left")
    ax.axhline(eps, color="k", lw=0.6, ls="--")
    ax.set_xlabel("Share acted on")
    ax.set_ylabel("Wrong-trigger rate")
    ax.set_xlim(-0.02, 1.1)
    ax.set_title("(a) All gates", fontsize=7)
    ax.legend(fontsize=5.3, loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2,
              handlelength=1, columnspacing=0.6)

    m = pd.read_csv(RES / f"site_{TAG}_matched_perlab.csv")
    ax = axes[1]
    for lab, col in [("Noreika", "#2a9d55"), ("Wamsley", "#1f5fa8"), ("DeGennaro", "#c2571a")]:
        q = m[m.lab == lab]
        ax.plot(q.rate, q.wrong, "s-", color=col, ms=2.2, lw=0.9, label=f"{lab.replace('DeGennaro', 'De Gennaro')}")
        ax.fill_between(q.rate, q.lo, q.hi, color=col, alpha=0.12, lw=0)
        ax.axhline(q.base.iloc[0], color=col, lw=0.7, ls=":")
    ax.axhline(eps, color="k", lw=0.6, ls="--")
    ax.set_xlabel("Share of site acted on")
    ax.set_ylabel("Wrong-trigger rate")
    ax.set_title("(b) Per site: detector vs base rate", fontsize=7)
    ax.legend(fontsize=5.3, loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, handlelength=1.5)

    y = pd.read_csv(RES / "synth_summary.csv")
    lines = [("local|Prior-only@0.1", "Prior-only", "#555555", "o--"),
             ("local|Platt@0.1", "Local Platt", "#3f8fd0", "^-"),
             ("local|SCP@0.1", "Local SCP", "#1f5fa8", "s-"),
             ("other|SCP@0.1", "Other-lab SCP", "#c2571a", "o-"),
             ("online|Feedback@0.1", "FB, cold start", "#8fd19e", "*-"),
             ("online|Feedback+local@0.1", "FB+local", "#2a9d55", "*-")]
    for k, (col_, ttl, lab) in enumerate([("wrong", "(c) Semi-synthetic: error", "Wrong-trigger rate"),
                                          ("recall", "(d) Semi-synthetic: recall", "Dream recall")]):
        ax = axes[2 + k]
        for pol, name, col, st in lines:
            q = y[y.policy == pol].sort_values("within_stage_auc")
            ax.plot(q.within_stage_auc, q[col_], st, color=col, ms=2.5, lw=0.9, label=name)
        yv = pd.read_csv(RES / "synth_summary_vary.csv")
        q = yv[yv.policy == "local|Platt@0.1"].sort_values("within_stage_auc")
        ax.plot(q.within_stage_auc, q[col_], ":", color="#3f8fd0", lw=1.1,
                label="Local Platt, lab-varying effect")
        if col_ == "wrong":
            ax.axhline(eps, color="k", lw=0.6, ls="--")
        ax.axvline(0.555, color="#999999", lw=0.6, ls=":")
        ax.set_xlabel("Within-stage AUROC")
        ax.set_ylabel(lab)
        ax.set_title(ttl, fontsize=7)
    axes[2].legend(fontsize=5.3, loc="upper center", bbox_to_anchor=(1.2, -0.26), ncol=3,
                   handlelength=1.5, columnspacing=0.8)
    axes[1].set_xticks([0.2, 0.6, 1.0])
    for a in axes[2:]:
        a.set_xticks([0.6, 0.7, 0.8])
    fig.subplots_adjust(left=0.065, right=0.985, top=0.915, bottom=0.37, wspace=0.48)
    for o in OUT:
        fig.savefig(o / "mm_fig2_gates.pdf")


if __name__ == "__main__":
    fig1()
    fig2()
