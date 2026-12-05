"""Whitening per band (Adapt v3, arm `v3_band`; pre-registered).

A trial is split into bands that sum to the trial exactly: the FFT of the reflect-padded trial is multiplied by
weights that add up to 1 at every frequency (raised-cosine crossovers), and each product is transformed back and
cropped. Each band is then whitened with R^-1/2 of that band's own reference covariance, and the whitened bands
are summed. With no crossover (one band) this is the broadband whitening of `eegproj.align`.

The split uses one trial at a time, so it mixes nothing between trials. Labels are never used.
"""
from __future__ import annotations

import numpy as np

BAND_EDGES = (8.0, 13.0, 20.0, 30.0)     # crossovers in Hz; on 5-45 Hz data: 5-8, 8-13, 13-20, 20-30, 30-45
BAND_WIDTH = 1.0                         # half-width of each crossover, Hz
BAND_PAD = 250                           # reflect padding on each side, samples (1 s at 250 Hz)


def band_masks(n: int, sfreq: float, edges=BAND_EDGES, width: float = BAND_WIDTH) -> np.ndarray:
    """(n_bands, n // 2 + 1) weights on the rfft bins of an n-sample signal; every column sums to 1."""
    f = np.fft.rfftfreq(n, 1.0 / sfreq)
    low = [np.where(f <= e - width, 1.0,
                    np.where(f >= e + width, 0.0, 0.5 * (1.0 + np.cos(np.pi * (f - (e - width)) / (2.0 * width)))))
           for e in edges]
    if not low:
        return np.ones((1, len(f)))
    return np.stack([low[0]] + [low[i] - low[i - 1] for i in range(1, len(low))] + [1.0 - low[-1]])


def band_split(X: np.ndarray, sfreq: float, edges=BAND_EDGES, width: float = BAND_WIDTH,
               pad: int = BAND_PAD) -> np.ndarray:
    """X (..., T) -> (n_bands, ..., T), float64. The bands sum to X."""
    X = np.asarray(X, dtype=np.float64)
    T = X.shape[-1]
    Xp = np.pad(X, [(0, 0)] * (X.ndim - 1) + [(pad, pad)], mode="reflect")
    F = np.fft.rfft(Xp, axis=-1)
    masks = band_masks(Xp.shape[-1], sfreq, edges, width)
    return np.stack([np.fft.irfft(F * m, n=Xp.shape[-1], axis=-1)[..., pad:pad + T] for m in masks])


def _inv_sqrt(R: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(R)
    if w.min() <= 0:
        raise ValueError(f"reference covariance not positive definite (min eigenvalue {w.min():.3g})")
    return (V * w ** -0.5) @ V.T


def whiten_bands_offline(X: np.ndarray, sfreq: float, edges=BAND_EDGES) -> np.ndarray:
    """Training people. X (n, C, T), one recording: each band whitened with the mean covariance of all n trials of
    that band (Euclidean alignment per band); the whitened bands summed. float32."""
    out = np.zeros(X.shape, np.float64)
    for Xb in band_split(X, sfreq, edges):
        R = np.einsum("nct,ndt->cd", Xb, Xb) / (Xb.shape[0] * Xb.shape[2])
        out += np.einsum("cd,ndt->nct", _inv_sqrt(R), Xb)
    return out.astype(np.float32)


def whiten_bands_causal(X: np.ndarray, sfreq: float, n_ref: int, edges=BAND_EDGES) -> np.ndarray:
    """Validation and test people. X (n, C, T) in recording order. Per band: trials 0..n_ref-1 are whitened with the
    mean covariance of those n_ref trials; trial k >= n_ref with the mean covariance of trials 0..k-1 (strictly
    earlier). The whitened bands are summed. float32."""
    out = np.zeros(X.shape, np.float64)
    for Xb in band_split(X, sfreq, edges):
        covs = np.einsum("nct,ndt->ncd", Xb, Xb) / Xb.shape[2]
        csum = np.concatenate([np.zeros_like(covs[:1]), np.cumsum(covs, axis=0)])     # csum[k] = sum of covs[:k]
        out[:n_ref] += np.einsum("cd,ndt->nct", _inv_sqrt(csum[n_ref] / n_ref), Xb[:n_ref])
        for k in range(n_ref, len(Xb)):
            out[k] += _inv_sqrt(csum[k] / k) @ Xb[k]
    return out.astype(np.float32)
