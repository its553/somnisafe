"""EDF reading and harmonisation: channel regions, notch, band-pass, resample, crop.

DREAM stores one EDF per awakening containing the signal *up to* the awakening.
Subject ID is in the EDF patient-code subfield and Case ID in the patient-name subfield.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import mne
import numpy as np

mne.set_log_level("ERROR")

REGIONS = {
    "central": ["C3", "C4", "CZ", "C1", "C2"],
    "frontal": ["F3", "F4", "FZ", "F1", "F2", "FP1", "FP2", "AF3", "AF4",
                # all-frontal bipolar derivations (LODE headband has no referential EEG)
                "FP1-F7", "FP1-F8", "FP2-F7", "FP2-F8"],
}

# second token of a derivation that marks a reference rather than a scalp electrode
_REFS = {"A1", "A2", "M1", "M2", "REF", "A1+A2", "M1+M2", "AVG", "AV", "LE", "CAR", ""}


def canonical_channel(name: str) -> str:
    """'EEG C3-A2' -> 'C3', 'F3-REF' -> 'F3', 'C3:M2' -> 'C3', 'Fp1-A1+A2' -> 'FP1'.
    Scalp-to-scalp bipolar pairs keep both names ('EEG Fp1-O1' -> 'FP1-O1') so they
    are not mistaken for a referential channel. 'E36' stays 'E36'."""
    n = name.upper().replace("EEG", "").strip()
    parts = [t for t in re.split(r"[-:/ ]", n) if t != ""] or [n]
    if len(parts) >= 2 and parts[1] not in _REFS:
        return f"{parts[0]}-{parts[1]}"
    return parts[0]


@dataclass
class Window:
    data: np.ndarray          # (n_regions, n_samples) at target sfreq
    regions: list[str]
    sfreq: float
    available_s: float        # seconds of signal in the file
    subject: str
    case: str
    orig_sfreq: float
    channels_used: dict


def read_ids(raw: mne.io.BaseRaw) -> tuple[str, str]:
    info = raw.info.get("subject_info") or {}
    subj = str(info.get("his_id", "") or "")
    # mne maps EDF patient name subfield into first_name/last_name
    case = "_".join(str(info.get(k, "")) for k in ("first_name", "last_name") if info.get(k))
    return subj, case


_VOLT = {"V", "MV", "UV", "\u00b5V".upper(), "\u03bcV".upper(), "NV"}


def _read_edf(path: str):
    """read_raw_edf, retrying via a temp copy with the start-time field zeroed when the
    header holds an impossible clock time (some Oudiette files)."""
    try:
        return mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    except ValueError as e:
        if "must be in" not in str(e):
            raise
        import os, shutil, tempfile
        tmp = os.path.join(tempfile.mkdtemp(), os.path.basename(path))
        shutil.copyfile(path, tmp)
        with open(tmp, "r+b") as f:
            f.seek(176)
            f.write(b"00.00.00")
        raw = mne.io.read_raw_edf(tmp, preload=False, verbose="ERROR")
        raw._somnisafe_tmp = tmp
        return raw


def load_window(path: str, win_s: float = 30.0, sfreq: float = 100.0,
                l_freq: float = 0.5, h_freq: float = 40.0, mains: float | None = None,
                regions: dict = REGIONS, bad_channels: tuple = ()) -> Window | None:
    """Return the last `win_s` seconds before awakening, region-averaged. None if
    the file is shorter than win_s or has no channel in any region (logged by caller)."""
    raw = _read_edf(path)
    subj, case = read_ids(raw)
    # channels whose header unit is not a voltage ('n/a', '') store values in uV already
    units = getattr(raw, "_orig_units", {}) or {}
    orig = raw.info["sfreq"]
    dur = raw.n_times / orig
    if dur < win_s:
        return None
    canon = {ch: canonical_channel(ch) for ch in raw.ch_names if ch not in bad_channels}
    picks, used = {}, {}
    for reg, names in regions.items():
        chs = [ch for ch, c in canon.items() if c in names]
        if chs:
            picks[reg], used[reg] = chs, chs
    if not picks:
        return None
    all_chs = sorted({c for v in picks.values() for c in v})
    raw.crop(tmin=max(0.0, dur - win_s - 5.0)).pick(all_chs).load_data()  # +5 s filter pad
    if mains and orig > 2 * mains:
        raw.notch_filter(mains)
    raw.filter(l_freq, min(h_freq, orig / 2 - 1), fir_design="firwin")
    if orig != sfreq:
        raw.resample(sfreq)
    x = raw.get_data(units="uV")
    for i, ch in enumerate(raw.ch_names):
        if str(units.get(ch, "uV")).strip().upper() not in _VOLT:
            x[i] /= 1e6
    x = x[:, -int(round(win_s * sfreq)):]
    idx = {ch: i for i, ch in enumerate(raw.ch_names)}
    regs = list(picks)
    data = np.stack([x[[idx[c] for c in picks[r]]].mean(0) for r in regs])
    return Window(data, regs, sfreq, dur, subj, case, orig, used)
