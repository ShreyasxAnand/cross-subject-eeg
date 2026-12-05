"""Rest features for the Adapt network and the rest-based comparison arm (Stage 4).

Per person and session, from that session's resting recording (about 60 s, the preprocessed `rest` array of
`eegproj.data.load_subject`, already band-passed like the trials):
- log10 power per channel in 2 Hz bins from 5 Hz: [5, 7), [7, 9), ..., [29, 31) Hz, 13 bins (the last bin
  reaches 31 Hz so every bin is 2 Hz wide); power from Welch's method, 2 s Hann segments, 50% overlap
  (0.5 Hz resolution, 4 frequencies per bin, mean power in the bin);
- training people (session 1): the same features on overlapping 20 s windows (5 s step: 9 windows of a 60 s
  recording); the training loop draws one window per person each epoch;
- validation and test people (session 2): the full recording.
Standardised per (channel, bin) with the mean and SD of the training people's window features, inside the fold
(leakage rule: validation and test people contribute only their own unlabelled rest).

Also `rest_std`: each channel's standard deviation over the full rest recording (arm B2).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

BIN_EDGES = np.arange(5.0, 31.0 + 1e-9, 2.0)            # 5, 7, ..., 31 -> 13 bins of 2 Hz
WIN_S, STEP_S, SEG_S = 20.0, 5.0, 2.0


def log_band_power(x: np.ndarray, sfreq: float) -> np.ndarray:
    """x (C, T) -> (C, n_bins) log10 mean power in each bin."""
    nper = int(round(SEG_S * sfreq))
    f, p = welch(x, fs=sfreq, nperseg=nper, noverlap=nper // 2, window="hann", axis=-1)
    out = np.stack([p[:, (f >= lo) & (f < hi)].mean(axis=1) for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:])],
                   axis=1)
    return np.log10(out).astype(np.float32)


def window_features(rest: np.ndarray, sfreq: float) -> np.ndarray:
    """(n_windows, C, n_bins): 20 s windows, 5 s step, from the start of the recording."""
    w, step = int(round(WIN_S * sfreq)), int(round(STEP_S * sfreq))
    starts = range(0, rest.shape[1] - w + 1, step)
    return np.stack([log_band_power(rest[:, a:a + w], sfreq) for a in starts])


def full_features(rest: np.ndarray, sfreq: float) -> np.ndarray:
    """(C, n_bins) from the whole recording."""
    return log_band_power(rest, sfreq)


class RestStandardiser:
    """Mean and SD per (channel, bin) over the training people's window features (all windows, all people)."""

    def fit(self, train_windows: dict) -> "RestStandardiser":
        allw = np.concatenate([w for w in train_windows.values()])          # (people * windows, C, bins)
        self.mean_ = allw.mean(axis=0).astype(np.float32)
        self.std_ = (allw.std(axis=0) + 1e-6).astype(np.float32)
        return self

    def transform(self, f: np.ndarray) -> np.ndarray:
        return ((f - self.mean_) / self.std_).astype(np.float32)


def fold_rest_features(load, train: list[int], heldout: list[int], sfreq: float):
    """`load(subject, session) -> rest array`. Returns (train_windows {s: (W, C, B)}, fixed {s: (C, B)}, scaler):
    training people's standardised session-1 windows, held-out (validation + test) people's standardised
    session-2 full-recording features, and the fitted RestStandardiser."""
    tw = {s: window_features(load(s, "1"), sfreq) for s in train}
    sc = RestStandardiser().fit(tw)
    tw = {s: sc.transform(w) for s, w in tw.items()}
    fixed = {s: sc.transform(full_features(load(s, "2"), sfreq)) for s in heldout}
    return tw, fixed, sc


def rest_std(rest: np.ndarray) -> np.ndarray:
    """(C,) standard deviation of each channel over the full rest recording."""
    return rest.std(axis=1).astype(np.float32)
