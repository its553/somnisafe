"""How much new-lab data does calibration need? Sweep the share of the held-out lab's
subjects used for calibration (the model is never retrained on the new lab).

Usage: python scripts/sitecal_sweep.py --features data/cache/features_w30.parquet
Writes results/sitecal_sweep_<tag>.csv (pooled over labs, per seed) and a figure.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_detection import META, risk_threshold  # noqa: E402
from somnisafe.conformal import SplitConformal, gate_decision  # noqa: E402
from somnisafe.models import fit_predict  # noqa: E402
from somnisafe.splits import leave_one_lab_out_sitecal  # noqa: E402

FRACS = [0.1, 0.2, 0.3, 0.4, 0.5]
ALPHA = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/cache/features_w30.parquet")
    ap.add_argument("--model", default="logreg")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    df = pd.read_parquet(ROOT / args.features).reset_index(drop=True)
    tag = Path(args.features).stem
    feat = [c for c in df.columns if c not in META]
    X, y = df[feat].to_numpy(float), df["label"].to_numpy(int)
    subj = (df.dataset + "/" + df.subject).to_numpy()

    rows = []
    for seed in range(args.seeds):
        for frac in FRACS:
            for sp in leave_one_lab_out_sitecal(df, site_cal=frac, seed=seed):
                p_cal, p_te = fit_predict(args.model, X[sp["train"]], y[sp["train"]],
                                          [X[sp["cal"]], X[sp["test"]]], seed=seed)
                yt = y[sp["test"]]
                base = {"seed": seed, "frac": frac, "lab": sp["test_lab"], "n": len(yt),
                        "n_c0": int((yt == 0).sum()), "n_c1": int((yt == 1).sum()),
                        "cal_subjects": len(np.unique(subj[sp["cal"]])),
                        "cal_n": len(sp["cal"])}
                policies = {}
                for mond in (False, True):
                    cp = SplitConformal(ALPHA, mond).fit(p_cal, y[sp["cal"]])
                    sets = cp.predict_sets(p_te)
                    policies["Mondrian CP" if mond else "Split CP"] = (
                        gate_decision(sets, 1), sets[np.arange(len(yt)), yt])
                t = risk_threshold(p_cal[:, 1], y[sp["cal"]], ALPHA)
                act = p_te[:, 1] >= t
                policies["Tuned threshold"] = (act, None)
                for name, (act, covered) in policies.items():
                    rows.append({**base, "policy": name, "n_act": int(act.sum()),
                                 "wrong": int((yt[act] == 0).sum()),
                                 "cov0_n": int(covered[yt == 0].sum()) if covered is not None else np.nan})

    r = pd.DataFrame(rows)
    res = ROOT / "results"
    r.to_csv(res / f"sitecal_sweep_{tag}.csv", index=False)
    s = r.groupby(["policy", "frac", "seed"])[["n", "n_c0", "n_act", "wrong", "cov0_n", "cal_subjects"]].sum()
    s["act_rate"] = s.n_act / s.n
    s["act_error"] = s.wrong / s.n_act.replace(0, np.nan)
    s["coverage_c0"] = s.cov0_n / s.n_c0
    out = s[["act_rate", "act_error", "coverage_c0"]].groupby(level=["policy", "frac"]).agg(["mean", "std"])
    subj_per_lab = r.groupby("frac").apply(lambda d: d.groupby(["seed", "lab"]).cal_subjects.first().median())
    print(out.round(3).to_string())
    print("\nMedian calibration subjects per lab:", subj_per_lab.to_dict())

    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.1))
    col = {"Split CP": "#1f5fa8", "Mondrian CP": "#c2571a", "Tuned threshold": "#555555"}
    ticks = [f"{int(f * 100)}%\n({subj_per_lab[f]:.0f})" for f in FRACS]
    for pol in col:
        q = out.loc[pol]
        axes[0].errorbar(q.index, q[("act_error", "mean")], q[("act_error", "std")], fmt="o-", ms=2,
                         lw=0.9, capsize=1.5, elinewidth=0.6, color=col[pol], label=pol)
        axes[1].plot(q.index, q[("act_rate", "mean")], "o-", ms=2, lw=0.9, color=col[pol])
    axes[0].axhline(ALPHA, color="#2a9d55", lw=0.6, label="Threshold target")
    axes[0].set_ylabel("Wrong-trigger rate")
    axes[1].set_ylabel("Share acted on")
    for ax in axes:
        ax.set_xticks(FRACS, ticks, fontsize=5.5)
    fig.supxlabel("Share of new-lab subjects used for calibration (median subjects per lab)",
                  fontsize=6.5, y=0.17)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=5.5)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(res / "figures" / f"{tag}_fig4_sitecal.pdf")
    (ROOT / "paper/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "paper/figures" / f"{tag}_fig4_sitecal.pdf")


if __name__ == "__main__":
    main()
