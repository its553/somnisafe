"""Matched operating points: is the feedback gate better at selecting, or does it just act less?

Re-derives the main experiment's late-fusion predictions (same splits, seeds and model; checked
against the saved test probabilities) and traces each gate's operating curve by sweeping its
target eps over 0.02-0.40: local SCP, local tuned threshold, local Platt, prior-only, Retune+local
and FB+local (eta = 0.05, paper's stream order). For each curve it reports pooled wrong-trigger
rate, recall, action rate and reports per 100 awakenings, and interpolates the wrong-trigger rate
at matched recall and at matched action rate, with 95% subject-cluster bootstrap CIs (lab-
stratified; the interpolation is redone in every replicate).

Usage: python scripts/matched_operating.py -> results/matched_{curves,recall,actrate}.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mm_detect import late_fusion, modality_columns  # noqa: E402
from run_detection import risk_threshold  # noqa: E402
from somnisafe.conformal import SplitConformal, gate_decision  # noqa: E402
from somnisafe.selection import feedback_trace, platt, retune_gate  # noqa: E402

EPS = np.round(np.arange(0.02, 0.401, 0.02), 2)
B = 1000
METHODS = ["Local SCP", "Local threshold", "Local Platt", "Prior-only", "Retune+local", "FB+local"]


def main():
    df = pd.read_parquet(ROOT / "data/cache/features_mm_w30.parquet").reset_index(drop=True)
    y = df.label.to_numpy(int)
    subj = (df.dataset + "/" + df.subject).to_numpy()
    labs = df.lab.astype(str).to_numpy()
    mods = modality_columns(df)
    avail = {m: df[c].notna().any(axis=1).to_numpy() for m, c in mods.items()}
    saved = pd.read_parquet(ROOT / "results/rev_mm_late_all_stage_decisions.parquet",
                            columns=["seed", "frac", "lab", "idx", "p"])
    saved = saved[np.isclose(saved.frac, 0.3)]
    rows = []
    for seed in range(5):
        for lab in sorted(np.unique(labs)):
            site, rest = np.flatnonzero(labs == lab), np.flatnonzero(labs != lab)
            if len(np.unique(subj[site])) < 4:
                continue
            a, b = next(GroupShuffleSplit(1, test_size=0.25, random_state=seed).split(rest, groups=subj[rest]))
            tr = rest[a]
            p_site = late_fusion(df, mods, avail, tr, site, y, seed, with_stage=True)
            p_of = dict(zip(site, p_site))
            ti, li = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(site, groups=subj[site]))
            te, loc = site[ti], site[li]
            p_te, p_loc = np.array([p_of[i] for i in te]), np.array([p_of[i] for i in loc])
            ref = saved[(saved.seed == seed) & (saved.lab == lab)].set_index("idx").p
            assert np.allclose(ref.loc[te].to_numpy(), p_te, atol=1e-9), (seed, lab)
            y_te, y_loc = y[te], y[loc]
            rng = np.random.default_rng(seed)
            su = rng.permutation(np.unique(subj[te]))
            rank = {s_: i for i, s_ in enumerate(su)}
            order = np.lexsort((te, [rank[s_] for s_ in subj[te]]))
            inv = np.argsort(order)
            pl = platt(p_loc, y_loc, p_te)
            P = lambda p: np.c_[1 - p, p]  # noqa: E731
            for eps in EPS:
                cp = SplitConformal(eps).fit(P(p_loc), y_loc)
                th = min(risk_threshold(p_loc, y_loc, eps), 1.0)
                dec = {"Local SCP": gate_decision(cp.predict_sets(P(p_te)), 1),
                       "Local threshold": p_te >= risk_threshold(p_loc, y_loc, eps),
                       "Local Platt": pl >= 1 - eps,
                       "Prior-only": np.full(len(te), y_loc.mean() >= 1 - eps),
                       "Retune+local": retune_gate(p_te[order], y_te[order], eps, p_loc, y_loc)[inv]}
                fa, fq, _, _ = feedback_trace(p_te[order], y_te[order], eps, th, 0.05, 1.0, None, seed)
                dec["FB+local"] = fa[inv]
                rep = {"Retune+local": dec["Retune+local"], "FB+local": dec["FB+local"]}
                for m, d in dec.items():
                    r = rep.get(m, np.zeros(len(te), bool))
                    rows.append(pd.DataFrame({"seed": seed, "lab": lab, "eps": eps, "method": m,
                                              "k": lab + "|" + subj[te], "act": d, "wrong": d & (y_te == 0),
                                              "hit": d & (y_te == 1), "dream": y_te == 1, "rep": r, "n": 1}))
        print("seed", seed, "done", flush=True)
    d = pd.concat(rows, ignore_index=True)
    sums = d.groupby(["method", "eps", "lab", "k"])[["act", "wrong", "hit", "dream", "rep", "n"]].sum()
    curves = sums.groupby(["method", "eps"]).sum()
    curves["wrong_rate"] = curves.wrong / curves.act.clip(lower=1)
    curves["recall"] = curves.hit / curves.dream
    curves["act_rate"] = curves.act / curves.n
    curves["reports_per100"] = 100 * curves.rep / curves.n
    curves.reset_index().to_csv(ROOT / "results/matched_curves.csv", index=False)

    # bootstrap over (lab, subject), shared across methods and eps
    keys = sums.loc[METHODS[0]].loc[EPS[0]].index
    labs_k = keys.get_level_values(0).to_numpy()
    rng = np.random.default_rng(0)
    mult = np.zeros((B, len(keys)))
    for lab in np.unique(labs_k):
        pos = np.flatnonzero(labs_k == lab)
        mult[:, pos] = np.array([np.bincount(rng.integers(0, len(pos), len(pos)), minlength=len(pos)) for _ in range(B)])

    def curve_arrays(m, w):
        W, H, A = [], [], []
        for e in EPS:
            s = sums.loc[m].loc[e].reindex(keys).fillna(0)
            W.append(w @ s.wrong.to_numpy(float))
            H.append(w @ s.hit.to_numpy(float))
            A.append(w @ s.act.to_numpy(float))
        D = w @ sums.loc[m].loc[EPS[0]].reindex(keys).fillna(0).dream.to_numpy(float)
        N = w @ sums.loc[m].loc[EPS[0]].reindex(keys).fillna(0).n.to_numpy(float)
        W, H, A = map(np.array, (W, H, A))
        with np.errstate(invalid="ignore", divide="ignore"):
            return W / A, H / D, A / N

    def interp(xs, ys, x0):
        o = np.argsort(xs)
        xs, ys = xs[o], ys[o]
        ok = ~np.isnan(ys)
        xs, ys = xs[ok], ys[ok]
        if len(xs) < 2 or x0 < xs.min() or x0 > xs.max():
            return np.nan
        return float(np.interp(x0, xs, ys))

    out = {"recall": [], "act": []}
    targets = {"recall": [0.25, 0.30, 0.35, 0.40, 0.45], "act": [0.20, 0.25, 0.30, 0.35]}
    ones = np.ones(len(keys))
    est = {m: curve_arrays(m, ones) for m in METHODS}
    boots = {m: [curve_arrays(m, mult[b]) for b in range(B)] for m in METHODS}
    for kind, xi in (("recall", 1), ("act", 2)):
        for x0 in targets[kind]:
            for m in METHODS:
                e = interp(est[m][xi], est[m][0], x0)
                bs = np.array([interp(bb[xi], bb[0], x0) for bb in boots[m]])
                rp = interp(est[m][xi], curves.loc[m].reports_per100.to_numpy(), x0) if m in ("FB+local", "Retune+local") else 0.0
                out[kind].append({"target": x0, "method": m, "wrong": e,
                                  "lo": np.nanpercentile(bs, 2.5) if np.isfinite(bs).sum() > B / 2 else np.nan,
                                  "hi": np.nanpercentile(bs, 97.5) if np.isfinite(bs).sum() > B / 2 else np.nan,
                                  "reports_per100": rp})
    # paired differences at matched recall 0.40 and matched action rate 0.30 (same replicates)
    pairs = [("FB+local", "Local SCP"), ("FB+local", "Local Platt"), ("FB+local", "Retune+local"),
             ("FB+local", "Prior-only"), ("Local Platt", "Local SCP")]
    pd_rows = []
    for kind, xi, x0 in (("recall", 1, 0.40), ("act", 2, 0.30)):
        for a_, b_ in pairs:
            ea, eb = interp(est[a_][xi], est[a_][0], x0), interp(est[b_][xi], est[b_][0], x0)
            diff = np.array([interp(boots[a_][k][xi], boots[a_][k][0], x0) - interp(boots[b_][k][xi], boots[b_][k][0], x0)
                             for k in range(B)])
            pd_rows.append({"matched": kind, "at": x0, "a": a_, "b": b_, "diff_pts": 100 * (ea - eb),
                            "lo": 100 * np.nanpercentile(diff, 2.5), "hi": 100 * np.nanpercentile(diff, 97.5)})
    pdf = pd.DataFrame(pd_rows)
    pdf.to_csv(ROOT / "results/matched_paired.csv", index=False)
    print(pdf.round(2).to_string(index=False))
    for kind in out:
        t = pd.DataFrame(out[kind])
        t.to_csv(ROOT / f"results/matched_{'recall' if kind == 'recall' else 'actrate'}.csv", index=False)
        pd.set_option("display.width", 200)
        print(f"\n== wrong-trigger rate at matched {kind}")
        print(t.pivot(index="target", columns="method", values="wrong").round(3).to_string())
    print(curves.reset_index()[["method", "eps", "wrong_rate", "recall", "act_rate", "reports_per100"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
