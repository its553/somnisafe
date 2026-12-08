"""Build paper/supplement.tex (proofs + extended tables generated from results/*.csv).

Usage: python scripts/make_supplement.py && tectonic -X compile paper/supplement.tex
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def f(x, k=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{k}f}"


def tab(df, cols, heads, caption, align=None):
    align = align or "l" + "r" * (len(cols) - 1)
    rows = [" & ".join(str(r[c]) for c in cols) + r" \\" for _, r in df.iterrows()]
    return "\n".join([r"\begin{longtable}{" + align + "}", r"\caption{" + caption + r"}\\", r"\toprule",
                      " & ".join(heads) + r" \\", r"\midrule", r"\endfirsthead", r"\toprule",
                      " & ".join(heads) + r" \\", r"\midrule", r"\endhead", *rows, r"\bottomrule", r"\end{longtable}"])


def esc(s):
    return str(s).replace("_", r"\_").replace("|", r"$|$").replace("%", r"\%").replace("&", r"\&")


parts = []
# all gates
s = pd.read_csv(R / "rev_mm_late_all_stage_summary.csv")
g = pd.read_csv(R / "site_mm_late_all_stage_guarantees.csv").set_index("policy")
s["gate"] = s.policy.map(esc)
s["W"] = [f"{f(r.wrong)} [{f(r.wrong_lo)}, {f(r.wrong_hi)}]" if r.n_act else "--" for r in s.itertuples()]
s["A"], s["Rc"], s["Rr"] = s.act_rate.map(f), s.recall.map(f), s.ratio.map(lambda x: f(x, 2))
s["S"] = [f"{int(g.loc[p].labs_meet)}/{int(g.loc[p].labs_acting)}" if p in g.index else "" for p in s.policy]
parts.append(tab(s, ["gate", "A", "W", "Rc", "Rr", "S"], ["Gate", "Acted", "Wrong [95\\% CI]", "Recall", "$R$", "Sites"],
                 "All gates and variants (late-fusion detector, 30\\% local share, 5 seeds; paper's stream order). "
                 "Sites at $\\varepsilon=0.1$ only, TWC excluded. query$|$ rows: share of awakenings on which a report was requested.",
                 "p{5.2cm}rlrrr"))
# per lab
p = pd.read_csv(R / "perlab_main.csv")
p["lab"] = p.lab.map(esc)
for k in ("no_dream", "auroc"):
    p[k] = p[k].map(f)
gates = [("other|SCP@0.1", "Oth.\\ SCP"), ("local|SCP@0.1", "Loc.\\ SCP"), ("local|Prior-only@0.1", "Prior"),
         ("online|Feedback@0.1", "FB-cold"), ("online|Feedback+local@0.1", "FB+local")]
for gt, name in gates:
    p[name] = [f"{f(a, 2)}/{f(w, 2)}/{f(r, 2)}" for a, w, r in zip(p[f"{gt}|act"], p[f"{gt}|wrong"], p[f"{gt}|recall"])]
p["n"] = p.test_awakenings_per_seed.map(lambda x: f"{x:.0f}")
parts.append(tab(p, ["lab", "n", "test_subjects", "no_dream", "auroc"] + [n for _, n in gates],
                 ["Lab", "$n$/seed", "Subj.", "No dream", "AUROC"] + [n for _, n in gates],
                 "Per held-out lab (test subjects, 30\\% local share). Gate cells: acted/wrong/recall. AUROC only for labs with $\\geq$10 of each class.",
                 "lrrrr" + "l" * len(gates)))
# primary + AUROC CIs
pr = pd.read_csv(R / "stats_primary.csv")
pr["a"], pr["b"] = pr.a.map(esc), pr.b.map(esc)
pr["d"] = [f"{x:+.1f} [{lo:+.1f}, {hi:+.1f}]" for x, lo, hi in zip(pr.diff_wrong_pts, pr.lo, pr.hi)]
pr["r"] = [f"{x:+.1f} [{lo:+.1f}, {hi:+.1f}]" for x, lo, hi in zip(pr.diff_recall_pts, pr.recall_lo, pr.recall_hi)]
pr["pb"], pr["ph"] = pr.p_boot.map(lambda x: f(x, 4)), pr.p_holm.map(lambda x: f(x, 4))
parts.append(tab(pr, ["a", "b", "d", "pb", "ph", "r"], ["$a$", "$b$", "$\\Delta$wrong (pts)", "$p$", "$p_{\\mathrm{Holm}}$", "$\\Delta$recall (pts)"],
                 "Primary comparisons: paired subject-bootstrap (2{,}000 replicates), two-sided bootstrap $p$, Holm over six tests.",
                 "p{3.0cm}p{3.0cm}lrrl"))
au = pd.read_csv(R / "stats_auroc.csv")
au["lab"] = au.lab.map(esc)
au["ci"] = [f"{f(a)} [{f(lo)}, {f(hi)}]" for a, lo, hi in zip(au.auroc, au.lo, au.hi)]
parts.append(tab(au, ["lab", "ci"], ["Lab", "AUROC [95\\% CI]"],
                 "Held-out-lab AUROC of the late-fusion detector on test subjects (subject-cluster bootstrap, 300 replicates).", "ll"))
# replay
rp = pd.read_csv(R / "replay_feedback.csv")
for c in ("q", "eta", "delay", "flip", "policy"):
    if c not in rp:
        rp[c] = np.nan
rp["cfg"] = [esc(f"{r.study}: start={r.start}" + (f", q={r.q:g}" if not np.isnan(r.q) else "") +
                 (f", eta={r.eta:g}" if not np.isnan(r.eta) else "") + (f", delay={r.delay:g}" if not np.isnan(r.delay) else "") +
                 (f", flip={r.flip:g}" if not np.isnan(r.flip) else "") + (f", {r.policy}" if isinstance(r.policy, str) else ""))
             for r in rp.itertuples()]
rp["W"] = [f"{f(w)} [{f(lo)}, {f(hi)}]" for w, lo, hi in zip(rp.wrong, rp.wrong_lo, rp.wrong_hi)]
rp["Rc"] = [f"{f(w)} [{f(lo)}, {f(hi)}]" for w, lo, hi in zip(rp.recall, rp.recall_lo, rp.recall_hi)]
rp["A"], rp["Q"], rp["L"] = rp.act_rate.map(f), rp.reports_per100.map(lambda x: f(x, 1)), rp.locked_streams.map(lambda x: f(x, 2))
parts.append(tab(rp, ["cfg", "W", "Rc", "A", "Q", "L"], ["Condition", "Wrong [CI]", "Recall [CI]", "Acted", "Rep./100", "Locked"],
                 "Offline feedback replay, $\\varepsilon=0.1$ (5 seeds $\\times$ 7 labs $\\times$ 10 stream orders unless stated; abstention rate = 1 $-$ acted; $\\eta=0.05$, $q=1$ unless stated). Locked: share of streams with lock-out.",
                 "p{4.4cm}llrrr"))
# ablation, harmonisation
ab = pd.read_csv(R / "ablation_groups.csv")
for c in ("random", "held_out_lab", "within_stage", "lab_id"):
    ab[c] = ab[c].map(f)
parts.append(tab(ab, ["group", "n_features", "random", "held_out_lab", "within_stage", "lab_id"],
                 ["Feature group", "Features", "Random", "Held-out lab", "Within stage", "Lab ID"],
                 "Feature-group ablation (logistic regression; AUROC; lab ID = balanced accuracy, chance 0.14)."))
hm = pd.read_csv(R / "harmonise.csv")
for c in ("auroc", "within", "lab_id"):
    hm[c] = hm[c].map(f)
parts.append(tab(hm, ["variant", "auroc", "within", "lab_id"], ["Variant", "Held-out AUROC", "Within stage", "Lab ID"],
                 "Harmonisation (late fusion + stage for z-score variants; MLP for DANN; 3 seeds for MLP/DANN)."))
xo = pd.read_csv(R / "synth_sweep_crossover.csv")
xo["platt_vs_prior"], xo["otherSCP_meets_eps"] = xo.platt_vs_prior.map(f), xo.otherSCP_meets_eps.map(f)
parts.append(tab(xo, ["shift", "seed", "frac", "platt_vs_prior", "otherSCP_meets_eps", "auc_range"],
                 ["Shift", "Marker seed", "Local share", "Platt = prior", "Other SCP $\\le\\varepsilon$", "AUROC range"],
                 "Semi-synthetic sweep: within-stage held-out-lab AUROC at which local Platt reaches the prior-only gate's wrong-trigger rate, and other-lab SCP reaches $\\varepsilon=0.1$ (linear interpolation over $\\delta\\in\\{0,\\dots,3\\}$; 3 model seeds each). At 10\\% local share the prior-only gate itself misses $\\varepsilon$."))

mc = pd.read_csv(R / "matched_curves.csv")
mc["method"] = mc.method.map(esc)
for c in ("wrong_rate", "recall", "act_rate"):
    mc[c] = mc[c].map(f)
mc["reports_per100"] = mc.reports_per100.map(lambda x: f(x, 1))
parts.append(tab(mc, ["method", "eps", "wrong_rate", "recall", "act_rate", "reports_per100"],
                 ["Gate", r"$\varepsilon$", "Wrong", "Recall", "Acted", "Rep./100"],
                 "Operating curves used for the matched comparisons (main experiment, paper's stream order)."))
mp = pd.read_csv(R / "matched_paired.csv")
mp["a"], mp["b"] = mp.a.map(esc), mp.b.map(esc)
mp["d"] = [f"{x:+.1f} [{lo:+.1f}, {hi:+.1f}]" for x, lo, hi in zip(mp.diff_pts, mp.lo, mp.hi)]
parts.append(tab(mp, ["matched", "at", "a", "b", "d"], ["Matched on", "Value", "$a$", "$b$", r"$\Delta$wrong, $a-b$ (pts)"],
                 "Paired differences at matched recall or action rate (1{,}000 subject-bootstrap replicates; interpolation redone per replicate)."))
proof = (ROOT / "paper/supplement_proof.tex").read_text(encoding="utf-8")
doc = r"""\documentclass[10pt]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,longtable,array}
\usepackage{newtxtext,newtxmath}
\usepackage{cite}
\title{Supplementary material: Knowing When Not to Act}
\date{}
\begin{document}
\maketitle
\noindent All numbers are generated by the scripts named in the repository README; this file is rebuilt by \texttt{scripts/make\_supplement.py}. Replay results are offline replays of archived awakenings, not closed-loop experiments.
""" + proof + r"\section{Extended tables}" + "\n\n".join(parts) + r"\bibliographystyle{IEEEtran}\bibliography{refs}\end{document}" + "\n"
(ROOT / "paper/supplement.tex").write_text(doc, encoding="utf-8")
print("wrote paper/supplement.tex")
