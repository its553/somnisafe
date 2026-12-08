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

proof = r"""
\section{Proofs}
\textbf{Setting.} For $t=1,\dots,T$: score $s_t\in[0,1]$, label $y_t\in\{0,1\}$, threshold $\theta_t$ ($\theta_1$ given), action $A_t=\mathbb{1}\{s_t\ge\theta_t\}$, query $Q_t\in\{0,1\}$, and
$\theta_{t+1}=\theta_t+\frac{\eta}{q}A_tQ_t(\mathbb{1}\{y_t=0\}-\varepsilon)$ with $\eta>0$, $\varepsilon\in(0,1)$, $q\in(0,1]$. Let $W_T=\sum_tA_t\mathbb{1}\{y_t=0\}$ and $N_T=\sum_tA_t$.

\textbf{Lemma.} If $\theta_1\le1+\eta/q$ then $\theta_t\le1+\eta(1-\varepsilon)/q\le1+\eta/q$ for all $t\ge2$.
\emph{Proof.} If $\theta_t\le1$, the update is at most $\frac{\eta}{q}(1-\varepsilon)$, so $\theta_{t+1}\le1+\eta(1-\varepsilon)/q$. If $\theta_t>1$, then $s_t\le1<\theta_t$, so $A_t=0$ and $\theta_{t+1}=\theta_t$. Induction on $t$. $\square$

\textbf{Proposition (i), $q=1$, $Q_t\equiv1$.} Telescoping, $\theta_{T+1}-\theta_1=\eta\sum_tA_t(\mathbb{1}\{y_t=0\}-\varepsilon)=\eta(W_T-\varepsilon N_T)$. By the lemma, $W_T-\varepsilon N_T\le(1+\eta-\theta_1)/\eta$. No assumption on how $(s_t,y_t)$ are generated is used; the sequence may be chosen adaptively, even with knowledge of $\theta_t$. Dividing by $N_T>0$ gives the ratio form. $\square$

\textbf{Proposition (ii), $q<1$.} Assume $Q_t\sim\mathrm{Bernoulli}(q)$ independently of everything else given the history $\mathcal{F}_{t-1}$ and $(s_t,y_t)$, and that $(s_t,y_t)$ does not depend on $Q_1,\dots,Q_{t-1}$ (an oblivious stream; it may still depend on earlier $s,y$). Then $A_t$ is determined by $\mathcal{F}_{t-1}$ and $s_t$, and $\mathbb{E}[Q_t/q\mid\mathcal{F}_{t-1},s_t,y_t]=1$. Telescoping and taking expectations,
$\mathbb{E}[\theta_{T+1}]-\theta_1=\eta\,\mathbb{E}\big[\sum_tA_t(\mathbb{1}\{y_t=0\}-\varepsilon)\big]=\eta\,\mathbb{E}[W_T-\varepsilon N_T]$, and by the lemma $\mathbb{E}[W_T-\varepsilon N_T]\le(1+\eta/q-\theta_1)/\eta$. Only this expected excess count is bounded; $\mathbb{E}[W_T/N_T]$ is not, because $N_T$ is random. The same argument holds for any query probabilities $q_t\in(0,1]$ chosen from the history (the uncertainty policy), with weight $1/q_t$ and $1+\eta/\min_tq_t$ in place of $1+\eta/q$. If querying changes later sleep, the stream depends on past queries and (ii) need not hold. $\square$

\textbf{Remark (delayed reports).} If the report of an action at $t$ is applied at $t+1+d$, at most $d$ updates are pending when $\theta$ first exceeds 1, so the final threshold including pending updates is at most $1+(d+1)\eta/q$ and, for $q=1$, $W_T-\varepsilon N_T\le(1+(d+1)\eta-\theta_1)/\eta$, i.e.\ the constant grows by $d$.

\textbf{Remark (wrong reports).} The bounds hold for the reported labels. If reports are flipped with probability $\rho$, the bound applies to the reported wrong count, not the true one.

\textbf{Remark (cap).} Clipping $\theta$ at a cap $c\le1$ removes total mass $C$ from the telescoping sum, so the constant gains $C/\eta$; $C$ is observable and reported in \texttt{results/rev\_*\_streams.csv}.
"""
doc = r"""\documentclass[10pt]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,longtable,array}
\usepackage{newtxtext,newtxmath}
\title{Supplementary material: Knowing When Not to Act}
\date{}
\begin{document}
\maketitle
\noindent All numbers are generated by the scripts named in the repository README; this file is rebuilt by \texttt{scripts/make\_supplement.py}. Replay results are offline replays of archived awakenings, not closed-loop experiments.
""" + proof + r"\section{Extended tables}" + "\n\n".join(parts) + r"\end{document}" + "\n"
(ROOT / "paper/supplement.tex").write_text(doc, encoding="utf-8")
print("wrote paper/supplement.tex")
