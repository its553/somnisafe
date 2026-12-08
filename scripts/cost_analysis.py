"""Interaction cost of each gate per 100 awakenings.

cost = c * wrong triggers + missed dreams + w * reports requested,
with c the cost of a wrong trigger relative to a missed cue and w the cost of waking the
sleeper for a report (batch gates request none at deployment; full-feedback online gates one
per action; ACI one per awakening; partial-feedback gates a share q of actions).
Usage: python scripts/cost_analysis.py --tag mm_late_all_stage -> results/cost_<tag>.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="mm_late_all_stage")
ap.add_argument("--eps", default="0.1")
a = ap.parse_args()
s = pd.read_csv(ROOT / f"results/rev_{a.tag}_summary.csv").set_index("policy")
d = pd.read_parquet(ROOT / f"results/rev_{a.tag}_decisions.parquet", columns=["frac", "y"])
pi = d[np.isclose(d.frac, 0.3)].y.mean()
GATES = {"Never act": None, "Always act": "ref|Always", "Other-lab SCP": "other|SCP", "Local SCP": "local|SCP",
         "Prior-only": "local|Prior-only", "Local Platt": "local|Platt", "Local CS": "local|CS",
         "FB cold": "online|Feedback", "FB+local": "online|Feedback+local",
         "FB+local q=.5": "online|Feedback+local-q0.5", "FB+local q=.25": "online|Feedback+local-q0.25",
         "FB+local q=.1": "online|Feedback+local-q0.1", "Retune+local": "online|Retune+local",
         "ACI+local": "online|ACI+local"}
rows = []
for name, pol in GATES.items():
    if pol is None:
        W, M, Q = 0.0, pi, 0.0
    else:
        key = pol if pol.startswith("ref|") else f"{pol}@{a.eps}"
        r = s.loc[key]
        W, M = r.act_rate * r.wrong, pi * (1 - r.recall)
        if "-q" in pol:
            Q = s.loc[key.replace("online|", "query|")].act_rate
        elif pol.startswith("online|ACI"):
            Q = 1.0
        elif pol.startswith("online|"):
            Q = r.act_rate
        else:
            Q = 0.0
    rows.append({"gate": name, "wrong_per100": 100 * W, "missed_per100": 100 * M, "reports_per100": 100 * Q})
t = pd.DataFrame(rows)
best = []
for w in (0.0, 0.5, 1.0):
    for c in (1, 2, 5, 10, 20):
        cost = c * t.wrong_per100 + t.missed_per100 + w * t.reports_per100
        i = cost.idxmin()
        best.append({"w": w, "c": c, "best": t.gate[i], "cost": cost[i],
                     "runner_up": t.gate[cost.nsmallest(2).index[1]]})
t.to_csv(ROOT / f"results/cost_{a.tag}_rates.csv", index=False)
b = pd.DataFrame(best)
b.to_csv(ROOT / f"results/cost_{a.tag}_best.csv", index=False)
pd.set_option("display.width", 200)
print(t.round(1).to_string(index=False))
print(b.round(1).to_string(index=False))
