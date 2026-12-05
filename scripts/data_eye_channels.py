"""Diagnostic only: OpenBMI channels near the eyes, which the 26-channel set leaves out.

Reads the same raw runs as `eegproj.data` (MOABB Lee2019_MI) and applies the same steps (MNE
0.5-45 Hz filter on the continuous run, resample to 250 Hz, cut trials by the stim channel), but
picks Fp1, Fp2, AF7, AF8, F7, F8, F9, F10 (plus F3, F4, C3, C4 for a same-pipeline check against
the cache) and keeps -1.5 to 3.5 s around the cue. Saves to cache/eyechan_sXX.npz; never touches the
loader's own cache files. Used to tell eye movements from brain activity in the < 1 Hz information
(A2). Nothing here feeds a network or a simulator value.

    python -m scripts.data_eye_channels
    python -m scripts.data_eye_channels --l-freq 5.0     # 5-45 Hz -> cache/eyechan_lfreq5p0_sXX.npz (Stage 1 at 5 Hz)
"""
from __future__ import annotations

import time
from pathlib import Path

import mne
import numpy as np

from eegproj.data import _EVENT_TO_LABEL, PreprocConfig, _filter_resample
from eegproj.folds import ALL_SUBJECTS

EYE = ["Fp1", "Fp2", "AF7", "AF8", "F7", "F8", "F9", "F10", "F3", "F4", "C3", "C4"]
CFG = PreprocConfig(tmin=-1.5, tmax=3.5)


def _pick(raw):
    lookup = {c.lower(): c for c in raw.ch_names}
    raw = raw.copy().pick([lookup[c.lower()] for c in EYE])
    raw.rename_channels({lookup[c.lower()]: c for c in EYE})
    return raw


def _epochs(raw):
    events = mne.find_events(raw, stim_channel="STI 014", shortest_event=0, verbose="ERROR")
    events = events[np.isin(events[:, 2], list(_EVENT_TO_LABEL))]
    eeg = _filter_resample(_pick(raw), CFG)
    scale = CFG.sfreq / raw.info["sfreq"]
    onsets = np.round(events[:, 0] * scale).astype(int) - int(round(raw.first_samp * scale))
    start, n = int(round(CFG.tmin * CFG.sfreq)), int(round((CFG.tmax - CFG.tmin) * CFG.sfreq))
    data = eeg.get_data(units="uV")
    X, y = [], []
    for o, c in zip(onsets, events[:, 2]):
        if o + start >= 0 and o + start + n <= data.shape[1]:
            X.append(data[:, o + start:o + start + n])
            y.append(_EVENT_TO_LABEL[c])
    return np.stack(X).astype(np.float32), np.array(y, np.int64)


def main():
    import argparse
    from dataclasses import replace
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--l-freq", type=float, help="high-pass edge (default: PreprocConfig's 0.5 Hz, file eyechan_sXX.npz)")
    args = ap.parse_args()
    prefix = "eyechan"
    if args.l_freq is not None:
        CFG = replace(CFG, l_freq=args.l_freq)
        prefix = f"eyechan_lfreq{args.l_freq:g}".replace(".", "p")
        if "p" not in prefix[len("eyechan_lfreq"):]:
            prefix += "p0"
    print(f"config: {CFG}; files cache/{prefix}_sXX.npz", flush=True)
    from moabb.datasets import Lee2019_MI
    ds = Lee2019_MI(train_run=True, test_run=True, resting_state=False)
    ds.sessions = [2]                  # session 2 only (the tested session): halves the memory
    t0 = time.time()
    for s in ALL_SUBJECTS:
        path = Path("cache") / f"{prefix}_s{s:02d}.npz"
        if path.exists():
            continue
        out = {}
        runs = ds._get_single_subject_data(s)
        for sess in runs:                                   # MOABB session name, here "2"
            Xs, ys = zip(*[_epochs(runs[sess][r]) for r in ("1train", "4test") if r in runs[sess]])
            out[f"{sess}/X"], out[f"{sess}/y"] = np.concatenate(Xs), np.concatenate(ys)
        np.savez(path, channels=np.array(EYE), **out)
        print(f"s{s:02d} {out['2/X'].shape} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
