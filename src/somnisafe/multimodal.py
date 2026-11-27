"""Extra modalities for the same awakening windows: posterior EEG, EOG and chin EMG.

Channel availability differs by lab (Table I of the paper):
  posterior EEG: O/P/PO electrodes, absent in LODE (frontal headband)
  EOG:  left-right horizontal derivation when both sides exist, else a single EOG channel;
        LODE has none, so its frontal-lateral bipolar F8-F7 is used as a horizontal-EOG proxy
  EMG:  chin (submental) EMG; absent in LODE and in Noreika's motor-tDCS study
Missing modalities stay NaN (models impute and add missingness indicators).

Most EOG/EMG features are scale-free (ratios, rates, shape), because amplitude units and
gains differ between amplifiers, which is itself a site fingerprint.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

from .preprocess import _VOLT, _read_edf, canonical_channel

POSTERIOR = ["O1", "O2", "OZ", "01", "P3", "P4", "PZ", "PO7", "PO8", "PO3", "PO4", "P7", "P8",
             "P1", "P2"]
EOG_PAIRS = [("LOC-A2", "ROC-A1"), ("E1", "E2"), ("EOG G", "EOG D"), ("EOG-HL", "EOG-HR"),
             ("EH1", "EH2"), ("EOG1", "EOG2")]
EOG_SINGLE = ["R-HEOG", "EOG1+", "EOG", "L-VEOG"]
EOG_PROXY = ["EEG F8-F7"]
EMG_PAIRS = [("EMG1", "EMG2")]
EMG_SINGLE = ["EMG", "EMG 1-EMG 2", "EMG 1-2", "EMG1+", "SM-M2"]


def _pick(names, pairs, singles):
    up = {n.upper().strip(): n for n in names}
    for a, b in pairs:
        if a in up and b in up:
            return [up[a], up[b]]
    for s in singles:
        if s in up:
            return [up[s]]
    return None


def _load(raw, chs, win_s, l_freq, h_freq, sfreq=100.0):
    units = getattr(raw, "_orig_units", {}) or {}
    orig = raw.info["sfreq"]
    dur = raw.n_times / orig
    r = raw.copy().crop(tmin=max(0.0, dur - win_s - 5.0)).pick(chs).load_data()
    r.filter(l_freq, min(h_freq, orig / 2 - 1), fir_design="firwin")
    if orig != sfreq:
        r.resample(sfreq)
    x = r.get_data(units="uV")
    for i, ch in enumerate(r.ch_names):
        if str(units.get(ch, "uV")).strip().upper() not in _VOLT:
            x[i] /= 1e6
    x = x[:, -int(round(win_s * sfreq)):]
    return x[0] - x[1] if len(chs) == 2 else x[0]


def eog_features(x: np.ndarray, fs: float = 100.0) -> dict:
    f, p = welch(x, fs=fs, nperseg=int(4 * fs))
    band = lambda lo, hi: np.trapz(p[(f >= lo) & (f < hi)], f[(f >= lo) & (f < hi)])  # noqa: E731
    tot = band(0.3, 15)
    d = np.diff(x) * fs
    mad = np.median(np.abs(d - np.median(d))) / 0.6745 + 1e-9
    above = np.abs(d) > 5 * mad
    onsets = np.flatnonzero(above[1:] & ~above[:-1])
    # refractory 0.3 s
    ev, last = 0, -1e9
    for o in onsets:
        if o - last > 0.3 * fs:
            ev, last = ev + 1, o
    dz = (d - d.mean()) / (d.std() + 1e-9)
    mob = np.sqrt(np.var(np.diff(x)) / (np.var(x) + 1e-12))
    mob2 = np.sqrt(np.var(np.diff(np.diff(x))) / (np.var(np.diff(x)) + 1e-12))
    return {"eog__log_power": float(np.log(np.var(x) + 1e-12)),
            "eog__rel_slow": float(band(0.3, 1) / tot) if tot > 0 else np.nan,
            "eog__rel_fast": float(band(2, 8) / tot) if tot > 0 else np.nan,
            "eog__rem_rate": ev / (len(x) / fs / 60),
            "eog__vel_kurtosis": float(np.mean(dz ** 4)),
            "eog__hjorth_mobility": float(mob),
            "eog__hjorth_complexity": float(mob2 / (mob + 1e-12))}


def emg_features(x: np.ndarray, fs: float = 100.0) -> dict:
    rms = lambda v: np.sqrt(np.mean(v ** 2)) + 1e-9  # noqa: E731
    n = len(x)
    late, early = x[-int(5 * fs):], x[: n - int(5 * fs)]
    b = int(0.25 * fs)
    env = np.sqrt(np.mean(x[: n // b * b].reshape(-1, b) ** 2, axis=1))
    sec = np.sqrt(np.mean(x[: n // int(fs) * int(fs)].reshape(-1, int(fs)) ** 2, axis=1))
    return {"emg__log_rms": float(np.log(rms(x))),
            "emg__late_early": float(np.log(rms(late) / rms(early))),
            "emg__phasic": float(np.mean(env > 3 * np.median(env))),
            "emg__env_cv": float(sec.std() / (sec.mean() + 1e-9))}


def extra_modalities(path: str, win_s: float = 30.0, bad_channels: tuple = ()) -> dict:
    """{'eog': signal or None, 'emg': ..., 'eog_proxy': bool, 'posterior_chs': [...]}"""
    raw = _read_edf(path)
    names = [n for n in raw.ch_names if n not in bad_channels]
    if raw.n_times / raw.info["sfreq"] < win_s:
        return {}
    out = {"eog_proxy": False}
    eog = _pick(names, EOG_PAIRS, EOG_SINGLE)
    if eog is None:
        eog = _pick(names, [], EOG_PROXY)
        out["eog_proxy"] = eog is not None
    out["eog"] = _load(raw, eog, win_s, 0.3, 15.0) if eog else None
    emg = _pick(names, EMG_PAIRS, EMG_SINGLE)
    out["emg"] = _load(raw, emg, win_s, 10.0, 45.0) if emg else None
    out["eog_chs"], out["emg_chs"] = eog, emg
    out["posterior_chs"] = [n for n in names if canonical_channel(n) in POSTERIOR]
    return out
