"""Figures for the revised paper.

Fig. 1: AUROC by evaluation scheme for stage only, EEG models and stage + EEG.
Fig. 2: (a) every gate at eps = 0.1: share acted on vs wrong-trigger rate (95% subject
        bootstrap CI), same model and test subjects; (b) local calibration budget.
Usage: python scripts/make_rev_figures.py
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
SCHEMES = [("random", "Random\nawakenings"), ("subject", "Held-out\nsubjects"), ("lolo", "Held-out\nlabs")]


def seed_auroc(df, pred):
    d = df[(df.pred == pred) & df.eligible]
    return d.groupby(["scheme", "seed"]).auroc.mean().groupby("scheme").agg(["mean", "std"])


def fig1():
    ex = pd.read_csv(RES / "detect_extra.csv")
    det = pd.read_csv(RES / "detection_features_w30.csv")
    det["eligible"] = (det.n_c0 >= 10) & (det.n_c1 >= 10)
    det["pred"] = det.model.map({"logreg": "EEG, LogReg", "lgbm": "EEG, LightGBM"})
    frames = [ex.replace({"pred": {"EEG": "EEG, LogReg (rerun)"}}), det[det.scheme != "lolo_site"]]
    if (RES / "detect_cnn.csv").exists():
        c = pd.read_csv(RES / "detect_cnn.csv")
        frames.append(c.replace({"pred": {"CNN": "EEG, 1D CNN"}}))
    allr = pd.concat(frames, ignore_index=True)
    preds = [("Stage only", "#9a9a9a"), ("EEG, LogReg", "#1f5fa8"), ("EEG, LightGBM", "#6f9fd8"),
             ("EEG, 1D CNN", "#2a9d55"), ("Stage + EEG", "#c2571a")]
    preds = [p for p in preds if (allr.pred == p[0]).any()]
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    w = 0.8 / len(preds)
    for k, (p, col) in enumerate(preds):
        s = seed_auroc(allr, p)
        x = np.arange(3) + (k - (len(preds) - 1) / 2) * w
        ax.bar(x, [s.loc[sc, "mean"] for sc, _ in SCHEMES], w, yerr=[s.loc[sc, "std"] for sc, _ in SCHEMES],
               color=col, label=p, error_kw={"lw": 0.6, "capsize": 1.2})
        print(p, s.round(3).to_dict())
    ax.axhline(0.5, color="k", lw=0.5, ls=":")
    ax.set_ylim(0.45, 0.78)
    ax.set_xticks(range(3), [l for _, l in SCHEMES])
    ax.set_ylabel("AUROC")
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, fontsize=5.5, loc="upper center",
               handlelength=1, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    for o in OUT:
        fig.savefig(o / "rev_fig1_detection.pdf")


GROUP = {"other": ("Other-lab cal.", "#c2571a", "o"), "free": ("Label-free site adapt.", "#7b5ea7", "D"),
         "local": ("Local labels", "#1f5fa8", "s"), "ref": ("No abstention", "#555555", "x")}
OFF = {"Prior": (-3, -4), "Platt": (3, -4), "SCP": (3, -6), "Thr": (3, 2), "CS": (-3, 2),
       "Re+SCP": (3, -1), "Re+CS": (3, 2), "MCP": (3, 2), "wCS": (3, 1), "wSCP": (3, -3),
       "EM": (-3, -5), "BBSE": (3, 1), "Shift": (3, 0)}
SHORT = {"SCP": "SCP", "MCP": "MCP", "Threshold": "Thr", "CS": "CS", "wSCP": "wSCP", "wCS": "wCS",
         "Prior EM": "EM", "Prior BBSE": "BBSE", "Prior-only": "Prior", "Prior shift": "Shift",
         "Platt": "Platt", "Retrain+SCP": "Re+SCP", "Retrain+CS": "Re+CS", "Always": "Always",
         "Argmax": "Argmax"}


def fig2(tag="logreg_all", eps=0.1):
    s = pd.read_csv(RES / f"rev_{tag}_summary.csv")
    s = s[s.policy.str.endswith(f"@{eps}") | ~s.policy.str.contains("@")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for g, (lab, col, mk) in GROUP.items():
        q = s[s.policy.str.startswith(g + "|")]
        ax.errorbar(q.act_rate, q.wrong, yerr=[q.wrong - q.wrong_lo, q.wrong_hi - q.wrong], fmt=mk, ms=3,
                    color=col, elinewidth=0.6, capsize=1.2, label=lab)
        for _, r in q.iterrows():
            name = SHORT.get(r.policy.split("|")[1].split("@")[0], "")
            dx, dy = OFF.get(name, (3, 1))
            ax.annotate(name, (r.act_rate, r.wrong), xytext=(dx, dy), textcoords="offset points",
                        fontsize=5, color=col, ha="right" if dx < 0 else "left")
    ax.axhline(eps, color="#2a9d55", lw=0.7, label=f"Target {eps:g}")
    ax.set_xlabel("Share of test awakenings acted on")
    ax.set_ylabel("Wrong-trigger rate (95% CI)")
    ax.set_xlim(-0.02, 1.08)
    h_a, l_a = ax.get_legend_handles_labels()
    ax.set_title("(a) All gates, same model and test subjects", fontsize=7)

    b = pd.read_csv(RES / f"rev_{tag}_budget.csv")
    ax = axes[1]
    d0 = pd.read_parquet(RES / f"rev_{tag}_decisions.parquet")
    import importlib.util
    spec = importlib.util.spec_from_file_location("ra", ROOT / "scripts/rev_analysis.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    rows = []
    for frac, g in d0.groupby("frac"):
        pol = f"other|SCP@{eps}"
        r = ra.summarise(ra.per_subject_sums(g, [pol]), [pol]).iloc[0].to_dict()
        rows.append({"frac": frac, **r})
    oth = pd.DataFrame(rows)
    x_of = b.groupby("frac").loc_subj.first()
    lines = [(f"local|SCP@{eps}", "Local SCP", "#1f5fa8", "s-"), (f"local|CS@{eps}", "Local CS", "#3f8fd0", "^-"),
             (f"local|Prior-only@{eps}", "Prior-only", "#555555", "o--")]
    for pol, name, col, st in lines:
        q = b[b.policy == pol].sort_values("frac")
        x = x_of.loc[q.frac].to_numpy()
        ax.plot(x, q.wrong, st, color=col, ms=2.5, lw=0.9, label=name)
        ax.fill_between(x, q.wrong_lo, q.wrong_hi, color=col, alpha=0.12, lw=0)
    x = x_of.loc[oth.frac].to_numpy()
    ax.plot(x, oth.wrong, "o-", color="#c2571a", ms=2.5, lw=0.9, label="Other-lab SCP")
    ax.axhline(eps, color="#2a9d55", lw=0.7)
    ax.set_xticks(x_of.to_numpy(), [f"{int(v)}" for v in x_of.to_numpy()])
    ax.set_xlabel("Local calibration subjects (median per lab)")
    ax.set_ylabel("Wrong-trigger rate")
    ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4,
              handlelength=1.5, columnspacing=0.8)
    ax.set_title("(b) Local calibration budget", fontsize=7)
    axes[0].legend(h_a, l_a, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=5,
                   handlelength=1.2, columnspacing=0.8)
    fig.tight_layout()
    for o in OUT:
        fig.savefig(o / "rev_fig2_gates.pdf")


if __name__ == "__main__":
    fig1()
    fig2()
