"""Helpers shared by the analysis scripts: data loading, folds, bootstrap, covariance features.

Run the scripts from the repo root, after the training batches they read:  python -m analysis.<script>
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from eegproj.data import PreprocConfig, load_subject
from eegproj.folds import ALL_SUBJECTS, dev_folds

OUT = Path("results/analysis")
PRE = PreprocConfig(l_freq=5.0)                       # the 5 Hz cache every run decoded from
SF = 250.0
N_REF = 20
# fine bands for full-window covariances; index 9 is the broad 8-30 Hz band
BANDS = [(5, 8), (8, 10), (10, 13), (13, 16), (16, 20), (20, 26), (26, 35), (35, 45), (8, 13), (8, 30)]
FOLD = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}

_subjects: dict = {}


def subject(s: int) -> dict:
    """{"1": {"X", "y", "rest"}, "2": {...}} from the 5 Hz cache (kept in memory)."""
    if s not in _subjects:
        _subjects[s] = load_subject(s, PRE, "cache")
    return _subjects[s]


def boot(d, n: int = 10_000, seed: int = 0):
    d = np.asarray(d, dtype=np.float64)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def fmt(d) -> str:
    m, lo, hi = boot(d)
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def invsqrtm(R):
    w, V = np.linalg.eigh(R)
    return (V * w ** -0.5) @ V.T


def logm_spd(C):
    w, V = np.linalg.eigh(C)
    return (V * np.log(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


_IU = np.triu_indices(26)
_COEF = np.where(_IU[0] == _IU[1], 1.0, np.sqrt(2.0))


def tangent(C, ref, shrink=0.05):
    """Trial covariances (n, C, C), reference (C, C) -> tangent vectors (n, C(C+1)/2) at the reference
    (whiten by the reference, shrink toward the identity, matrix log, upper triangle). The shrinkage keeps the
    log finite: a 3 s trial in a 2-3 Hz band has fewer independent samples than channels."""
    W = invsqrtm(ref)
    n = C.shape[-1]
    M = W @ C @ W
    M = (1 - shrink) * M + shrink * np.eye(n) * (np.trace(M, axis1=-2, axis2=-1)[..., None, None] / n)
    L = logm_spd(M)
    iu = np.triu_indices(n)
    coef = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return L[:, iu[0], iu[1]] * coef
