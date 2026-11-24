"""Handcrafted features per region: 5 relative band powers, aperiodic exponent/offset,
sample entropy, 3 Hjorth parameters = 11 per region."""
from __future__ import annotations

import warnings

import antropy as ant
import numpy as np
from scipy.signal import welch

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 16), "beta": (16, 30)}


def _aperiodic(freqs, psd, fmin=1.0, fmax=40.0):
    try:
        from specparam import SpectralModel
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sm = SpectralModel(aperiodic_mode="fixed", verbose=False, max_n_peaks=6)
            sm.fit(freqs, psd, [fmin, fmax])
            off, exp = sm.get_params("aperiodic")
        return float(off), float(exp)
    except Exception:
        m = (freqs >= fmin) & (freqs <= fmax) & (psd > 0)
        slope, off = np.polyfit(np.log10(freqs[m]), np.log10(psd[m]), 1)
        return float(off), float(-slope)


def region_features(x: np.ndarray, sfreq: float) -> dict:
    f, p = welch(x, fs=sfreq, nperseg=int(4 * sfreq))
    tot_m = (f >= 0.5) & (f <= 40)
    tot = np.trapz(p[tot_m], f[tot_m])
    out = {}
    for b, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        out[f"rel_{b}"] = float(np.trapz(p[m], f[m]) / tot) if tot > 0 else np.nan
    out["ap_offset"], out["ap_exponent"] = _aperiodic(f, p)
    out["sampen"] = float(ant.sample_entropy(x))
    act = float(np.var(x))
    mob, comp = ant.hjorth_params(x)
    out.update(hjorth_activity=np.log(act + 1e-12), hjorth_mobility=float(mob),
               hjorth_complexity=float(comp))
    return out


def window_features(data: np.ndarray, regions: list[str], sfreq: float) -> dict:
    feats = {}
    for r, x in zip(regions, data):
        for k, v in region_features(x, sfreq).items():
            feats[f"{r}__{k}"] = v
    return feats
