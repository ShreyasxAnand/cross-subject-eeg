"""Measured dials for the dial-conditioned Adapt network (arm T; pre-registered).

Per person and session, from the resting recording of the 0.5 Hz high-passed cache (specparam's 3-40 Hz fit breaks
on 5 Hz data):
  mu_freq      mu peak frequency (Hz): tallest specparam peak in 7-14 Hz of the C3 / C4 Laplacian rest spectrum
  mu_height    resting mu strength above the 1/f background (log10 power): that peak's height
  noise_slope  1/f slope: aperiodic exponent of the plain C3 / C4 rest spectrum (3-40 Hz)
  peak_found   1 if a mu peak was found, else 0
  power        (C,) log10 mean power spectral density over 3-40 Hz of each electrode (Welch, 4 s segments)
The first three are exactly `eegproj.measure.measure_person`'s rest measurements (called with a label-free stub
trial set, so its trial-based drop measurements return early and no labels are touched). No label is used.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

GLOBAL = ["mu_freq", "mu_height", "noise_slope"]
POWER_BAND = (3.0, 40.0)                 # measure_person's specparam fit range
WINDOW_S, WINDOW_STEP_S = 20.0, 1.0      # training: a random 20 s window per person and epoch, on a 1 s grid


def rest_dials(rest: np.ndarray, sfreq: float = 250.0) -> dict:
    """rest (C, T) in µV -> {"mu_freq", "mu_height", "noise_slope", "peak_found", "power" (C,)}."""
    from eegproj.measure import measure_person
    rest = np.asarray(rest, dtype=np.float64)
    stub = {"rest": rest, "X": np.zeros((1, rest.shape[0], int(3 * sfreq))), "y": np.zeros(1, np.int64)}
    m = measure_person(stub, sfreq)                 # 1 stub trial < 5 per class: trial measurements skipped
    f, psd = signal.welch(rest, sfreq, nperseg=int(4 * sfreq))
    band = (f >= POWER_BAND[0]) & (f <= POWER_BAND[1])
    return {"mu_freq": m["mu_freq"], "mu_height": m["mu_height"], "noise_slope": m["noise_slope"],
            "peak_found": float(np.isfinite(m["mu_freq"])), "power": np.log10(psd[:, band].mean(axis=1))}


def window_starts(n_samples: int, sfreq: float = 250.0) -> list[int]:
    w, step = int(WINDOW_S * sfreq), int(WINDOW_STEP_S * sfreq)
    return list(range(0, n_samples - w + 1, step))


class DialStandardiser:
    """Fitted on the fold's training people only (full session-1 recordings). A missing value (no mu peak; or a
    failed fit) is replaced by the training people's mean of that dial over the recordings where it was found;
    `peak_found` carries the miss. Then each global dial is z-scored, and each electrode's log power is z-scored
    per electrode. `peak_found` is passed through as 0 / 1."""

    def fit(self, rows: list[dict]) -> "DialStandardiser":
        G = np.array([[r[k] for k in GLOBAL] for r in rows], dtype=np.float64)
        self.fill_ = np.array([np.nanmean(G[:, j]) for j in range(G.shape[1])])
        G = np.where(np.isfinite(G), G, self.fill_)
        self.mean_, self.std_ = G.mean(axis=0), G.std(axis=0)
        P = np.stack([r["power"] for r in rows])
        self.pmean_, self.pstd_ = P.mean(axis=0), P.std(axis=0)
        if (self.std_ <= 0).any() or (self.pstd_ <= 0).any():
            raise ValueError("a dial is constant across the training people")
        return self

    def transform(self, r: dict) -> tuple[np.ndarray, np.ndarray]:
        """-> (global (4,) = 3 z-scored dials + peak_found, power (C,) z-scored), float32."""
        g = np.array([r[k] for k in GLOBAL], dtype=np.float64)
        g = np.where(np.isfinite(g), g, self.fill_)
        g = np.append((g - self.mean_) / self.std_, r["peak_found"])
        return g.astype(np.float32), ((r["power"] - self.pmean_) / self.pstd_).astype(np.float32)

    def state(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("fill_", "mean_", "std_", "pmean_", "pstd_")}
