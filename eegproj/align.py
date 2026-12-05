"""Label-free per-person input transforms for the comparison arms (Stage 4).

- `euclidean_align` (arm B): standard Euclidean alignment (He & Wu 2019). For one person and session, the
  reference R is the arithmetic mean of the trial covariances X_i X_i^T / T over all that session's trials
  (labels unused); every trial becomes R^(-1/2) X_i.
- `rescale_by_rest_std` (arm B2): each channel divided by its own standard deviation over the person's
  resting recording of the same session. No learning.
Both act on the band-passed microvolt trials of one person and session, before the fold's ChannelScaler.
"""
from __future__ import annotations

import numpy as np


def ea_matrix(X: np.ndarray) -> np.ndarray:
    """X (n_trials, C, T) -> R^(-1/2) (C, C), float64."""
    X = X.astype(np.float64)
    R = np.einsum("nct,ndt->cd", X, X) / (X.shape[0] * X.shape[2])
    w, V = np.linalg.eigh(R)
    if w.min() <= 0:
        raise ValueError(f"reference covariance not positive definite (min eigenvalue {w.min():.3g})")
    return (V * w ** -0.5) @ V.T


def euclidean_align(X: np.ndarray) -> np.ndarray:
    return np.einsum("cd,ndt->nct", ea_matrix(X), X.astype(np.float64)).astype(np.float32)


def rescale_by_rest_std(X: np.ndarray, rest: np.ndarray) -> np.ndarray:
    sd = rest.std(axis=1).astype(np.float64)
    return (X / sd[None, :, None]).astype(np.float32)


# Adapt v2: alignment from a 60 s reference that is not scored.

N_REF_TRIALS = 20                     # first 20 trials of a session = 60 s, the same length as the rest recording


def split_reference(X: np.ndarray, n_ref: int = N_REF_TRIALS) -> tuple[np.ndarray, np.ndarray]:
    """(reference trials, remaining trials): the first n_ref trials in recording order, and the rest."""
    return X[:n_ref], X[n_ref:]


def reference_matrix(ref: np.ndarray) -> np.ndarray:
    """R^(-1/2) from reference data: trials (n, C, T) -> mean trial covariance (as `ea_matrix`);
    a continuous recording (C, T) -> its covariance X X^T / T (no mean removal, like EA)."""
    return ea_matrix(ref if ref.ndim == 3 else ref[None])


def align(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """W (C, C) applied to every trial (n, C, T) or to a recording (C, T)."""
    if X.ndim == 2:
        return (W @ X.astype(np.float64)).astype(np.float32)
    return np.einsum("cd,ndt->nct", W, X.astype(np.float64)).astype(np.float32)
