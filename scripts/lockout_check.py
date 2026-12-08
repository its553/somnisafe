"""Lock-out diagnostics: in streams where the feedback gate locked out, compare FB's
wrong-trigger rate before lock-out with the error of always acting on the awakenings after it.
Usage: python scripts/lockout_check.py -> results/lockout_check.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from somnisafe.selection import feedback_trace, lockout_start  # noqa: E402

T = "mm_late_all_stage"
d = pd.read_parquet(ROOT / f"results/rev_{T}_decisions.parquet")
st = pd.read_csv(ROOT / f"results/rev_{T}_streams.csv")
rows = []
for gate, col in [("online|Feedback", "online|Feedback@0.1"), ("online|Feedback+local", "online|Feedback+local@0.1")]:
    s = st[(st.gate == gate) & np.isclose(st.frac, 0.3) & np.isclose(st.eps, 0.1)]
    for r in s.itertuples():
        g = d[(d.seed == r.seed) & np.isclose(d.frac, 0.3) & (d.lab == r.lab)]
        te, subj = g.idx.to_numpy(), g.subject.to_numpy()
        rng = np.random.default_rng(r.seed)
        su = rng.permutation(np.unique(subj))
        rank = {x: i for i, x in enumerate(su)}
        order = np.lexsort((te, [rank[x] for x in subj]))
        ps, ys = g.p.to_numpy()[order], g.y.to_numpy()[order]
        a, _, ths, _ = feedback_trace(ps, ys, 0.1, r.theta0, 0.05, 1.0, None, r.seed)
        assert (a == g[col].to_numpy()[order]).all()
        lk = lockout_start(ps, a, ths)
        if lk is None:
            continue
        pre = a[:lk]
        rows.append({"gate": gate, "lab": r.lab, "seed": r.seed, "acts_before": int(pre.sum()),
                     "wrong_before": int((pre & (ys[:lk] == 0)).sum()), "n_after": len(ps) - lk,
                     "nodream_after": int((ys[lk:] == 0).sum())})
o = pd.DataFrame(rows)
o.to_csv(ROOT / "results/lockout_check.csv", index=False)
for gate, g in o.groupby("gate"):
    print(gate, "streams", len(g), "FB wrong before lock-out", round(g.wrong_before.sum() / max(g.acts_before.sum(), 1), 3),
          f"({g.acts_before.sum()} acts)", "always-act error after", round(g.nodream_after.sum() / g.n_after.sum(), 3),
          f"({g.n_after.sum()} awakenings)")
