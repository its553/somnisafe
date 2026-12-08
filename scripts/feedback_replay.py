"""Offline feedback-replay study of the feedback gate (no new model training).

Replays the held-out-lab test streams of the main experiment (late-fusion detector, 30% local
subjects, 5 seeds x 7 labs) under:
  grid       q in {1, .5, .25, .1} x eta in {.02, .05, .1, .2} x start in {cold, local, 0.5, 0.7}
  orderings  10 stream orders per seed and lab (order 0 = the paper's; others reshuffle subjects),
             plus a fully shuffled-awakening order
  delay      reports arrive 0, 5 or 20 awakenings late
  noise      reports wrong with probability 0, .1, .2
  policy     uniform vs uncertainty-weighted vs query-first-B-then-freeze at matched budgets,
             and the no-feedback fixed threshold
Metrics pooled over labs, seeds and orderings: wrong-trigger rate (95% CI, subject-cluster
bootstrap stratified by lab), recall, acts and abstentions, reports per 100 awakenings, share
of streams locked out. This is replay of archived awakenings, not a closed-loop experiment.

Usage: python scripts/feedback_replay.py -> results/replay_*.csv
"""
from __future__ import annotations

import itertools
import zlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from somnisafe.selection import feedback_replay, lockout_start  # noqa: E402

T, EPS, B = "mm_late_all_stage", 0.1, 1000


def streams():
    d = pd.read_parquet(ROOT / f"results/rev_{T}_decisions.parquet",
                        columns=["seed", "frac", "lab", "idx", "subject", "y", "p"])
    d = d[np.isclose(d.frac, 0.3)]
    st = pd.read_csv(ROOT / f"results/rev_{T}_streams.csv")
    st = st[np.isclose(st.frac, 0.3) & np.isclose(st.eps, EPS)]
    th = st.pivot_table(index=["seed", "lab"], columns="gate", values="theta0")
    out = []
    for (seed, lab), g in d.groupby(["seed", "lab"]):
        out.append({"seed": seed, "lab": lab, "te": g.idx.to_numpy(), "subj": g.subject.to_numpy(),
                    "p": g.p.to_numpy(), "y": g.y.to_numpy(),
                    "th_cold": th.loc[(seed, lab), "online|Feedback"],
                    "th_local": th.loc[(seed, lab), "online|Feedback+local"]})
    return out


def order(stm, r):
    if r == "shuffle":
        return np.random.default_rng(7 + int(stm["seed"])).permutation(len(stm["p"]))
    rng = np.random.default_rng(int(stm["seed"]) if r == 0 else 1000 * r + int(stm["seed"]))
    su = rng.permutation(np.unique(stm["subj"]))
    rank = {x: i for i, x in enumerate(su)}
    return np.lexsort((stm["te"], [rank[x] for x in stm["subj"]]))


def run(sts, cfg, orders):
    rows = []
    for stm in sts:
        th0 = {"cold": stm["th_cold"], "local": stm["th_local"]}.get(cfg["start"], cfg["start"])
        th0 = min(float(th0), 1.0)
        for r in orders:
            o = order(stm, r)
            p, y, subj = stm["p"][o], stm["y"][o], stm["subj"][o]
            kw = dict(eta=cfg.get("eta", 0.05), q=cfg.get("q", 1.0), policy=cfg.get("policy", "uniform"),
                      delay=cfg.get("delay", 0), flip=cfg.get("flip", 0.0), budget=cfg.get("budget_of", None))
            if kw["policy"] == "first":  # match the uniform policy's realised budget on this stream
                a0, q0, _ = feedback_replay(p, y, EPS, th0, kw["eta"], cfg["q"], "uniform", seed=zlib.crc32(f"{stm['seed']}|{stm['lab']}|{r}".encode()))
                kw["budget"] = int(q0.sum())
            kw.pop("budget_of", None)
            a, qr, ths = feedback_replay(p, y, EPS, th0, seed=zlib.crc32(f"{stm['seed']}|{stm['lab']}|{r}".encode()), **kw)
            lk = lockout_start(p, a, ths)
            df = pd.DataFrame({"lab": stm["lab"], "k": stm["lab"] + "|" + subj, "act": a, "wrong": a & (y == 0),
                               "hit": a & (y == 1), "dream": y == 1, "qry": qr, "n": 1})
            g = df.groupby(["lab", "k"]).sum(numeric_only=True)
            g["locked"] = 0
            rows.append((g, lk is not None))
    agg = pd.concat([g for g, _ in rows]).groupby(level=[0, 1]).sum()
    return agg, float(np.mean([l for _, l in rows]))


def summarise(agg, lock, rng):
    labs = agg.index.get_level_values(0).to_numpy()
    A, W, H, D, Q, N = (agg[c].to_numpy(float) for c in ("act", "wrong", "hit", "dream", "qry", "n"))
    mult = np.zeros((B, len(agg)))
    for lab in np.unique(labs):
        pos = np.flatnonzero(labs == lab)
        mult[:, pos] = np.array([np.bincount(rng.integers(0, len(pos), len(pos)), minlength=len(pos)) for _ in range(B)])
    with np.errstate(invalid="ignore", divide="ignore"):
        wb = (mult @ W) / (mult @ A)
        rb = (mult @ H) / (mult @ D)
    return {"wrong": W.sum() / max(A.sum(), 1), "wrong_lo": np.nanpercentile(wb, 2.5), "wrong_hi": np.nanpercentile(wb, 97.5),
            "recall": H.sum() / D.sum(), "recall_lo": np.nanpercentile(rb, 2.5), "recall_hi": np.nanpercentile(rb, 97.5),
            "act_rate": A.sum() / N.sum(), "abstain_rate": 1 - A.sum() / N.sum(),
            "reports_per100": 100 * Q.sum() / N.sum(), "locked_streams": lock, "awakenings": int(N.sum())}


def main():
    sts = streams()
    rng = np.random.default_rng(0)
    orders = list(range(10))
    res = []

    def add(study, cfg, ords=orders):
        agg, lock = run(sts, cfg, ords)
        res.append({"study": study, **{k: v for k, v in cfg.items()}, **summarise(agg, lock, rng)})
        pd.DataFrame(res).to_csv(ROOT / "results/replay_feedback.csv", index=False)
        print(study, cfg, {k: round(v, 3) for k, v in res[-1].items() if k in ("wrong", "recall", "reports_per100")}, flush=True)

    for start in ("cold", "local"):
        add("no_feedback", {"start": start, "policy": "none"})
    for q, eta, start in itertools.product((1.0, 0.5, 0.25, 0.1), (0.02, 0.05, 0.1, 0.2), ("cold", "local", 0.5, 0.7)):
        add("grid", {"q": q, "eta": eta, "start": start})
    for start in ("cold", "local"):
        add("order_shuffled_awakenings", {"start": start}, ords=["shuffle"])
        for delay in (5, 20):
            add("delay", {"start": start, "delay": delay})
        for flip in (0.1, 0.2):
            add("noise", {"start": start, "flip": flip})
        for q in (0.5, 0.25, 0.1):
            for pol in ("uncertainty", "first"):
                add("policy", {"start": start, "q": q, "policy": pol})
    out = pd.DataFrame(res)
    out.to_csv(ROOT / "results/replay_feedback.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
