"""Reference features for Adapt v2.

A person's reference (the first 20 trials of the session, or the 60 s rest) is described, after the alignment
input stage and the fold's ChannelScaler, by its cross-spectral matrix in each of the 13 bins of Adapt v1
(`eegproj.rest_features.BIN_EDGES`: 2 Hz from 5 to 31 Hz): S_b (C x C, real part), from Welch segments of 2 s
(Hann, 50% overlap) inside each trial or along the recording, averaged over all segments and over the
frequencies in the bin. Its diagonal is the Welch power spectrum of each channel binned as in v1.

The encoder's features are log10 diag(Q S_b Q^T): per-channel band power of the reference after a spatial
transform Q (identity except during training, when Q is the random rotation of the mixing augmentation).
Because they are computed from S_b, the features of a rotated reference are exact without recomputing spectra.
Standardised per (channel, bin) with the fold's training people (Q = identity).
"""
from __future__ import annotations

import numpy as np

from .rest_features import BIN_EDGES, SEG_S


def _segments(x: np.ndarray, nper: int) -> np.ndarray:
    """x (C, T) -> (n_seg, C, nper), 50% overlap, from the start (as scipy's welch)."""
    step = nper // 2
    starts = range(0, x.shape[-1] - nper + 1, step)
    return np.stack([x[:, a:a + nper] for a in starts])


def band_cross_spectra(ref: np.ndarray, sfreq: float) -> np.ndarray:
    """ref: trials (n, C, T) or a recording (C, T) -> (n_bins, C, C) real cross-spectral density per bin."""
    nper = int(round(SEG_S * sfreq))
    trials = ref if ref.ndim == 3 else ref[None]
    seg = np.concatenate([_segments(t.astype(np.float64), nper) for t in trials])          # (S, C, nper)
    win = np.hanning(nper + 1)[:-1]                                                        # scipy's periodic Hann
    seg = seg - seg.mean(axis=-1, keepdims=True)                                           # welch detrend='constant'
    Z = np.fft.rfft(seg * win, axis=-1)                                                    # (S, C, F)
    f = np.fft.rfftfreq(nper, 1.0 / sfreq)
    scale = 2.0 / (sfreq * (win ** 2).sum())                                               # one-sided density
    out = []
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        k = (f >= lo) & (f < hi)
        Zk = Z[:, :, k]                                                                    # (S, C, Fk)
        S = np.einsum("scf,sdf->cd", Zk, np.conj(Zk)) / (Zk.shape[0] * Zk.shape[2])
        out.append((S * scale).real)
    return np.stack(out).astype(np.float32)                                                # (n_bins, C, C)


def log_power(S: np.ndarray, Q: np.ndarray | None = None) -> np.ndarray:
    """S (n_bins, C, C) [, Q (C, C)] -> (C, n_bins) log10 diag(Q S_b Q^T)."""
    if Q is not None:
        S = np.einsum("ci,bij,cj->bc", Q, S, Q)
    else:
        S = np.einsum("bcc->bc", S)
    return np.log10(S).T.astype(np.float32)


class RefStandardiser:
    """Mean and SD per (channel, bin) of the training people's log band powers (unrotated)."""

    def fit(self, feats: list[np.ndarray]) -> "RefStandardiser":
        a = np.stack(feats)
        self.mean_ = a.mean(axis=0).astype(np.float32)
        self.std_ = (a.std(axis=0) + 1e-6).astype(np.float32)
        return self

    def transform(self, f: np.ndarray) -> np.ndarray:
        return ((f - self.mean_) / self.std_).astype(np.float32)
