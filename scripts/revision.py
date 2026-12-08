"""Revision experiment: every gate on the SAME model and the SAME held-out-lab test subjects.

Per seed, held-out lab and local budget (share of the lab's subjects used at the site):
  source split: other labs -> train (75% of subjects) / other-lab calibration (25%)
  site split:   held-out lab -> local subjects (budget) / test subjects (rest)
Policies (target level eps for every gate):
  reference:  always act, argmax
  other-lab:  split CP, Mondrian CP, tuned threshold, conformal selection (BH)
  label-free: weighted split CP, weighted conformal selection (density ratio from a
              source-vs-site classifier on UNLABELLED local windows), prior shift (EM, BBSE)
  local:      prior-only, prior shift (local labels), local Platt, tuned threshold,
              split CP, Mondrian CP, conformal selection, retrain (+half the local subjects)
Writes results/rev_<tag>_decisions.parquet (one row per test awakening, a column per
policy x eps) and results/rev_<tag>_auroc.csv.

Usage: python scripts/revision.py [--model logreg|lgbm|cnn] [--labels all|strict] [--stage]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_detection import META, risk_threshold  # noqa: E402
from somnisafe.conformal import SplitConformal, gate_decision  # noqa: E402
from somnisafe.models import fit_predict  # noqa: E402
from somnisafe.records import annotate  # noqa: E402
from somnisafe.selection import (bbse_prior, conformal_pvalues, conformal_selection,  # noqa: E402
                                 density_ratio, em_prior, feedback_gate, feedback_trace, lockout_start,
                                 lord_pp, ltt_subject_threshold, retune_gate, aci_scp_gate,
                                 ltt_threshold, platt, prior_shift, weighted_conformal_selection,
                                 weighted_split_sets)

EPS = [0.05, 0.10]
EXTRA = ["experience", "file", "mm__eog_proxy"]
DELTA = 0.1  # LTT failure probability
ETA = 0.05  # feedback-gate step size, fixed a priori
QS = (0.1, 0.25, 0.5)  # partial-feedback query probabilities
STREAMS: list = []  # per-stream diagnostics of the feedback gates (bound, lock-out, queries)
CTX: dict = {}


def load(args):
    df = annotate(pd.read_parquet(ROOT / args.features).reset_index(drop=True), ROOT)
    win = None
    if args.model == "cnn":
        z = np.load(ROOT / "data/cache/windows_w30.npz")
        win = z["X"]
    if args.labels == "strict":  # experience vs no experience; drop "without recall"
        keep = (df.experience != "without recall").to_numpy()
        df, win = df[keep].reset_index(drop=True), (win[keep] if win is not None else None)
    feat = [c for c in df.columns if c not in META + EXTRA]
    if getattr(args, "modalities", "all") == "cf":
        feat = [c for c in feat if c.startswith(("central__", "frontal__"))]
    X = df[feat].to_numpy(float)
    if args.stage:
        X = np.c_[X, pd.get_dummies(df["stage"]).to_numpy(float)]
    if args.synth_delta is not None:
        X = np.c_[X, synthetic_marker(df, args.synth_delta, seed=args.synth_seed, vary=args.synth_vary,
                                      shift=args.synth_shift)]
    return df, X, win


SHIFTS = {"mild": (0.25, 0.85, 1.15), "base": (0.5, 0.7, 1.3), "strong": (1.0, 0.5, 1.5)}


def synthetic_marker(df, delta, seed=12345, vary=False, shift="base"):
    """Semi-synthetic within-stage signal: z = a_lab + b_lab * (delta * y + N(0, 1)).
    Independent of stage given the label, so its AUROC within every stage is
    Phi(delta / sqrt(2)); a_lab ~ N(0, 0.5) and b_lab ~ U(0.7, 1.3) add a site shift."""
    rng = np.random.default_rng(seed)
    labs = df["lab"].astype(str).to_numpy()
    sd, g_lo, g_hi = SHIFTS[shift]
    a = {l: rng.normal(0, sd) for l in sorted(set(labs))}
    b = {l: rng.uniform(g_lo, g_hi) for l in sorted(set(labs))}
    noise = rng.normal(0, 1, len(df))
    y = df["label"].to_numpy(float)
    dl = {l: delta * (rng.uniform(0.5, 1.5) if vary else 1.0) for l in sorted(set(labs))}
    return np.array([a[l] + b[l] * (dl[l] * yy + e) for l, yy, e in zip(labs, y, noise)])


def make_predictor(args, X, y, win, df=None):
    if args.model == "late":  # one logistic model per modality (+ stage), logits averaged
        from mm_detect import late_fusion, modality_columns
        mods = modality_columns(df)
        if args.modalities == "cf":
            mods = {k: v for k, v in mods.items() if k == "EEG central/frontal"}
        avail = {m: df[c].notna().any(axis=1).to_numpy() for m, c in mods.items()}

        def pred(tr, evals, seed):
            return [late_fusion(df, mods, avail, tr, e, y, seed, with_stage=True) for e in evals]
        return pred
    if args.model == "cnn":
        from somnisafe.cnn import fit_predict_cnn

        def pred(tr, evals, seed):
            return fit_predict_cnn(win[tr], y[tr], [win[e] for e in evals], seed=seed)
        return pred

    def pred(tr, evals, seed):
        return [p[:, 1] for p in fit_predict(args.model, X[tr], y[tr], [X[e] for e in evals], seed=seed)]
    return pred


def gates(p_srccal, y_srccal, p_loc, y_loc, p_te, w_srccal, w_te, eps,
          subj_srccal=None, subj_loc=None, y_te=None, order=None, seed=0):
    """All decisions for one level eps. Returns {policy: bool array over test}.
    Online gates see the test awakenings in stream `order` (subjects in random order, each
    subject's awakenings in recording order); the feedback gate uses a test label only after
    it has acted on that awakening (the dream report collected when the sleeper is woken)."""
    P = lambda p: np.c_[1 - p, p]  # noqa: E731
    out = {}
    for mond in (False, True):
        cp = SplitConformal(eps, mond).fit(P(p_srccal), y_srccal)
        out[f"other|{'MCP' if mond else 'SCP'}"] = gate_decision(cp.predict_sets(P(p_te)), 1)
    out["other|Threshold"] = p_te >= risk_threshold(p_srccal, y_srccal, eps)
    out["other|CS"] = conformal_selection(p_srccal, y_srccal, p_te, eps)
    # label-free site adaptation (unlabelled local windows only)
    out["free|wSCP"] = gate_decision(weighted_split_sets(P(p_srccal), y_srccal, P(p_te), eps,
                                                         w_srccal, w_te), 1)
    out["free|wCS"] = conformal_selection(p_srccal, y_srccal, p_te, eps, w_srccal, w_te)
    out["free|Prior EM"] = prior_shift(p_te, em_prior(p_loc)) >= 1 - eps
    out["free|Prior BBSE"] = prior_shift(p_te, bbse_prior(p_srccal, y_srccal, p_loc)) >= 1 - eps
    # labelled local subjects
    pi_loc = y_loc.mean()
    out["local|Prior-only"] = np.full(len(p_te), pi_loc >= 1 - eps)
    out["local|Prior shift"] = prior_shift(p_te, (y_loc.sum() + 1) / (len(y_loc) + 2)) >= 1 - eps
    out["local|Platt"] = platt(p_loc, y_loc, p_te) >= 1 - eps
    out["local|Threshold"] = p_te >= risk_threshold(p_loc, y_loc, eps)
    for mond in (False, True):
        cp = SplitConformal(eps, mond).fit(P(p_loc), y_loc)
        out[f"local|{'MCP' if mond else 'SCP'}"] = gate_decision(cp.predict_sets(P(p_te)), 1)
    out["local|CS"] = conformal_selection(p_loc, y_loc, p_te, eps)
    if subj_srccal is None:
        return out
    # high-probability and online gates
    out["other|LTT"] = p_te >= ltt_threshold(p_srccal, y_srccal, eps, DELTA)
    out["local|LTT"] = p_te >= ltt_threshold(p_loc, y_loc, eps, DELTA)
    out["local|LTT-subj"] = p_te >= ltt_subject_threshold(p_loc, y_loc, subj_loc, eps, DELTA, seed)
    out["free|WCS"] = weighted_conformal_selection(p_srccal, y_srccal, p_te, eps, w_srccal, w_te, seed)
    inv = np.argsort(order)
    for name, (sc, yc) in {"other": (p_srccal, y_srccal), "local": (p_loc, y_loc)}.items():
        pv = conformal_pvalues(sc, yc, p_te)
        out[f"{name}|LORD"] = lord_pp(pv[order], eps)[inv]
    th_src = min(risk_threshold(p_srccal, y_srccal, eps), 1.0)
    th_loc = min(risk_threshold(p_loc, y_loc, eps), 1.0)
    inv_cap = float(np.quantile(p_srccal, 0.95))  # lock-out cap: 95th pct of calibration scores
    starts = {"Feedback": (th_src, p_srccal, y_srccal), "Feedback+local": (th_loc, p_loc, y_loc)}
    ps, ys = p_te[order], y_te[order]
    for name, (th0, sc, yc) in starts.items():
        for q in (1.0,) + QS:
            for cap in (None, "cap"):
                if cap and q < 1:
                    continue
                a, qr, ths, clip = feedback_trace(ps, ys, eps, th0, ETA, q,
                                                  inv_cap if cap else None, seed)
                key = f"online|{name}" + (f"-q{q:g}" if q < 1 else "") + ("-cap" if cap else "")
                out[key] = a[inv]
                if q < 1:
                    out[key.replace("online|", "query|")] = qr[inv]
                lk = lockout_start(ps, a, ths)
                STREAMS.append({**CTX, "eps": eps, "gate": key, "theta0": th0, "T": len(ps),
                                "acts": int(a.sum()), "wrong": int((a & (ys == 0)).sum()),
                                "queries": int(qr.sum()), "clipped": clip,
                                "locked": lk is not None, "lost_share": (len(ps) - lk) / len(ps) if lk is not None else 0.0,
                                "bound": eps + (1 + ETA / q - th0 + clip) / (ETA * a.sum()) if a.sum() else np.nan})
        out[f"online|Retune{'' if name == 'Feedback' else '+local'}"] = retune_gate(ps, ys, eps, sc, yc)[inv]
        out[f"online|ACI{'' if name == 'Feedback' else '+local'}"] = aci_scp_gate(ps, ys, eps, sc, yc)[inv]
    for eta in (0.02, 0.1, 0.2):  # step-size sensitivity (main analysis uses ETA)
        out[f"eta|Feedback-{eta}"] = feedback_gate(ps, ys, eps, th_src, eta)[inv]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/cache/features_w30.parquet")
    ap.add_argument("--model", default="logreg")
    ap.add_argument("--labels", default="all")
    ap.add_argument("--stage", action="store_true", help="add one-hot sleep stage to features")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--fracs", default="0.1,0.2,0.3,0.4,0.5")
    ap.add_argument("--no-retrain", action="store_true")
    ap.add_argument("--synth-delta", type=float, default=None, help="add a semi-synthetic marker")
    ap.add_argument("--synth-vary", action="store_true", help="lab-varying marker effect U(0.5, 1.5) x delta")
    ap.add_argument("--synth-shift", default="base", choices=["mild", "base", "strong"])
    ap.add_argument("--synth-seed", type=int, default=12345)
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--modalities", default="all", help="mm features: all | cf (central/frontal only)")
    args = ap.parse_args()
    fracs = [float(f) for f in args.fracs.split(",")]
    tag = f"{args.model}_{args.labels}" + ("_stage" if args.stage else "")
    if "mm" in Path(args.features).stem:
        tag = "mm_" + tag + (f"_{args.modalities}" if args.modalities != "all" else "")
    if args.synth_delta is not None:
        tag += f"_synth{args.synth_delta:g}" + ("v" if args.synth_vary else "")
        if args.synth_shift != "base" or args.synth_seed != 12345:
            tag += f"_{args.synth_shift}_s{args.synth_seed}"
    tag += args.tag_suffix
    df, X, win = load(args)
    y = df["label"].to_numpy(int)
    subj = (df.dataset + "/" + df.subject).to_numpy()
    labs = df["lab"].astype(str).to_numpy()
    pred = make_predictor(args, X, y, win, df)
    print(f"{tag}: n={len(df)} prev={y.mean():.3f}", flush=True)

    rows, auc_rows = [], []
    for seed in range(args.seeds):
        for lab in sorted(np.unique(labs)):
            site = np.flatnonzero(labs == lab)
            if len(np.unique(subj[site])) < 4:
                continue
            rest = np.flatnonzero(labs != lab)
            g = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
            a, b = next(g.split(rest, groups=subj[rest]))
            tr, srccal = rest[a], rest[b]
            assert not set(subj[tr]) & set(subj[srccal]) and lab not in set(labs[tr])
            p_srccal, p_site = pred(tr, [srccal, site], seed)
            p_of = dict(zip(site, p_site))
            for frac in fracs:
                g2 = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
                ti, li = next(g2.split(site, groups=subj[site]))
                te, loc = site[ti], site[li]
                assert not set(subj[te]) & set(subj[loc])
                p_te = np.array([p_of[i] for i in te])
                p_loc = np.array([p_of[i] for i in loc])
                w_srccal, w_te = density_ratio(X[srccal], X[loc], [X[srccal], X[te]])
                rec = pd.DataFrame({"seed": seed, "frac": frac, "lab": lab, "idx": te,
                                    "subject": subj[te], "y": y[te], "p": p_te,
                                    "n_loc": len(loc), "n_loc_subj": len(np.unique(subj[loc])),
                                    "n_loc_c0": int((y[loc] == 0).sum()),
                                    "pi_loc": (y[loc].sum() + 1) / (len(loc) + 2),
                                    "p_platt": platt(p_loc, y[loc], p_te)})
                rng = np.random.default_rng(seed)
                su = rng.permutation(np.unique(subj[te]))
                rank = {s_: i for i, s_ in enumerate(su)}
                order = np.lexsort((te, [rank[s_] for s_ in subj[te]]))
                CTX.update(seed=seed, frac=frac, lab=lab)
                for eps in EPS:
                    for k, v in gates(p_srccal, y[srccal], p_loc, y[loc], p_te,
                                      w_srccal, w_te, eps, subj[srccal], subj[loc], y[te],
                                      order, seed).items():
                        rec[f"{k}@{eps}"] = v
                rec["ref|Always"] = True
                rec["ref|Argmax"] = p_te >= 0.5
                auc = {"seed": seed, "frac": frac, "lab": lab, "n_te": len(te),
                       "auroc": roc_auc_score(y[te], p_te) if len(np.unique(y[te])) == 2 else np.nan}
                # retrain with half of the local subjects, calibrate on the other half
                if not args.no_retrain and len(np.unique(subj[loc])) >= 2:
                    g3 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
                    la, lb = next(g3.split(loc, groups=subj[loc]))
                    p_lb, p_te2 = pred(np.r_[tr, loc[la]], [loc[lb], te], seed)
                    yb = y[loc[lb]]
                    for eps in EPS:
                        cp = SplitConformal(eps).fit(np.c_[1 - p_lb, p_lb], yb)
                        rec[f"local|Retrain+SCP@{eps}"] = gate_decision(
                            cp.predict_sets(np.c_[1 - p_te2, p_te2]), 1)
                        rec[f"local|Retrain+CS@{eps}"] = conformal_selection(p_lb, yb, p_te2, eps)
                    auc["auroc_retrain"] = (roc_auc_score(y[te], p_te2)
                                            if len(np.unique(y[te])) == 2 else np.nan)
                rows.append(rec)
                auc_rows.append(auc)
            print(f"seed {seed} {lab} done", flush=True)
    d = pd.concat(rows, ignore_index=True)
    d.to_parquet(ROOT / f"results/rev_{tag}_decisions.parquet")
    pd.DataFrame(auc_rows).to_csv(ROOT / f"results/rev_{tag}_auroc.csv", index=False)
    if STREAMS:
        pd.DataFrame(STREAMS).to_csv(ROOT / f"results/rev_{tag}_streams.csv", index=False)
    print("saved", d.shape)


if __name__ == "__main__":
    main()
