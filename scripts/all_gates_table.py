"""Supplementary table: every gate (pooled and per site) -> results/all_gates_table.md"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = "mm_late_all_stage"
s = pd.read_csv(ROOT / f"results/rev_{T}_summary.csv")
g = pd.read_csv(ROOT / f"results/site_{T}_guarantees.csv").set_index("policy")
lines = ["| Gate | eps | Acted | Wrong [95% CI] | Recall | R | Sites meeting eps / acting | Worst lab |",
         "|---|---|---|---|---|---|---|---|"]
for _, r in s.iterrows():
    name, eps = (r.policy.split("@") + ["-"])[:2]
    gg = g.loc[r.policy] if r.policy in g.index else None
    ci = f"{r.wrong:.3f} [{r.wrong_lo:.3f}, {r.wrong_hi:.3f}]" if r.n_act else "-"
    site = f"{int(gg.labs_meet)}/{int(gg.labs_acting)}" if gg is not None else "-"
    worst = f"{gg.worst_lab} {gg.worst_wrong:.2f}" if gg is not None and isinstance(gg.worst_lab, str) else "-"
    lines.append(f"| {name} | {eps} | {r.act_rate:.3f} | {ci} | {r.recall:.3f} | {r.ratio:.2f} | {site} | {worst} |")
hdr = ("# All gates (late-fusion PSG + stage detector, 30% local share, 5 seeds)\n\n"
       "Per-site columns are at eps = 0.1 only. `query|` rows give the share of awakenings on which a "
       "partial-feedback gate requested a report (woke the sleeper).\n\n")
(ROOT / "results/all_gates_table.md").write_text(hdr + "\n".join(lines) + "\n", encoding="utf-8")
print(len(lines) - 2, "rows")
