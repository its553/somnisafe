"""Figures and tables for the paper from results/*.csv (gate metrics pooled over held-out labs).

Usage: python scripts/make_figures.py --tag features_w30 [--model logreg]
  figures/<tag>_fig1_splits.pdf     balanced accuracy / AUROC by evaluation scheme
  figures/<tag>_fig2_coverage.pdf   class-wise coverage vs alpha, other-lab vs site calibration
  figures/<tag>_fig3_risk.pdf       wrong-trigger rate vs share acted on, both calibrations
  table_per_lab_<tag>.csv           held-out-lab results per lab (mean +- sd over seeds)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paper_numbers import detection_summary, pooled_gate  # noqa: E402

plt.rcParams.update({"font.size": 7, "figure.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
SCHEME = {"random": ("Random awakenings", "#c8d0d8"), "subject": ("Held-out subjects", "#7f93aa"),
          "lolo": ("Held-out lab", "#1f5fa8")}
POLICY = {("conformal", "False"): ("Split CP", "#1f5fa8", "o-"),
          ("conformal", "True"): ("Mondrian CP", "#c2571a", "s-"),
          ("threshold", "nan"): ("Tuned threshold", "#555555", "^--")}
CAL = {"lolo": "Other-lab calibration", "lolo_site": "New-lab calibration"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="logreg")
    args = ap.parse_args()
    tag, model = args.tag, args.model
    res, fig_dir = ROOT / "results", ROOT / "results/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    det = pd.read_csv(res / f"detection_{tag}.csv")
    gate = pd.read_csv(res / f"gate_{tag}.csv")
    ds = detection_summary(det)
    pg, always = pooled_gate(det, gate)

    # Fig 1: detection by evaluation scheme
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.7))
    models = sorted(ds.model.unique())
    schemes = [s for s in SCHEME if s in ds.scheme.unique()]
    w = 0.8 / len(schemes)
    for ax, met, title in zip(axes, ["bal_acc", "auroc"], ["Balanced accuracy", "AUROC"]):
        for j, sch in enumerate(schemes):
            d = ds[ds.scheme == sch].set_index("model").loc[models]
            ax.bar([i + w * j for i in range(len(models))], d[f"{met}_mean"], w * 0.95,
                   yerr=d[f"{met}_std"], color=SCHEME[sch][1], label=SCHEME[sch][0], capsize=1.5,
                   error_kw={"lw": 0.6})
        ax.axhline(0.5, color="k", lw=0.5, ls=":")
        ax.set_xticks([i + w * (len(schemes) - 1) / 2 for i in range(len(models))],
                      [{"logreg": "LogReg", "lgbm": "LightGBM"}[m] for m in models])
        ax.set_ylim(0.4, 0.8)
        ax.set_title(title)
    axes[0].legend(fontsize=5.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{tag}_fig1_splits.pdf")

    g = pg[(pg.model == model) & (pg.alpha > 0)]

    # Fig 2: class-wise coverage vs alpha (Mondrian vs split), two calibration settings
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.3), sharey=True)
    for ax, sch in zip(axes, ["lolo", "lolo_site"]):
        for mond, (lab, col, mk) in [("False", POLICY[("conformal", "False")]),
                                     ("True", POLICY[("conformal", "True")])]:
            q = g[(g.scheme == sch) & (g.policy == "conformal") & (g.mondrian == mond)]
            ax.plot(q.alpha, q.coverage_c0_mean, mk, ms=2, lw=0.9, color=col, label=f"{lab}, no dream")
            ax.plot(q.alpha, q.coverage_c1_mean, mk, ms=2, lw=0.9, color=col, alpha=0.4,
                    label=f"{lab}, dream")
        a = sorted(g.alpha.unique())
        ax.plot(a, [1 - x for x in a], "k:", lw=0.7, label="Target $1-\\alpha$")
        ax.set_title(CAL[sch])
        ax.set_xlabel("$\\alpha$")
    axes[0].set_ylabel("Coverage")
    axes[0].set_ylim(0.45, 1.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=5)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(fig_dir / f"{tag}_fig2_coverage.pdf")

    # Fig 3: wrong-trigger rate vs share acted on
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.3), sharey=True)
    for ax, sch in zip(axes, ["lolo", "lolo_site"]):
        for (pol, mond), (lab, col, mk) in POLICY.items():
            q = g[(g.scheme == sch) & (g.policy == pol) & (g.mondrian == mond)].sort_values("act_rate_mean")
            ax.plot(q.act_rate_mean, q.act_error_mean, mk, ms=2, lw=0.9, color=col, label=lab)
        am = pg[(pg.scheme == sch) & (pg.model == model) & (pg.policy == "argmax")].iloc[0]
        ax.plot(am.act_rate_mean, am.act_error_mean, "kx", ms=4, label="Argmax")
        ax.axhline(always[sch], color="k", ls=":", lw=0.7, label="Always act")
        ax.axhline(0.10, color="#2a9d55", ls="-", lw=0.5, alpha=0.6, label="10% target")
        ax.set_title(CAL[sch])
        ax.set_xlim(0, 1)
    fig.supxlabel("Share of awakenings acted on", fontsize=7, y=0.17)
    axes[0].set_ylabel("Wrong-trigger rate")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=5)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(fig_dir / f"{tag}_fig3_risk.pdf")

    # Per-lab table
    lolo = det[det.scheme == "lolo"]
    lolo.groupby(["fold", "model"])[["n", "n_c0", "n_c1", "bal_acc", "auroc", "ece"]].agg(
        ["mean", "std"]).round(3).to_csv(res / f"table_per_lab_{tag}.csv")
    # self-contained copy for the paper (Overleaf cannot reach ../results)
    import shutil
    paper_figs = ROOT / "paper/figures"
    paper_figs.mkdir(parents=True, exist_ok=True)
    for f in fig_dir.glob(f"{tag}_fig*.pdf"):
        shutil.copy2(f, paper_figs / f.name)
    print(f"Wrote {tag} figures to {fig_dir} and paper/figures")


if __name__ == "__main__":
    main()
