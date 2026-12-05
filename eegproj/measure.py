"""Measure the dials on a person's recordings (guide, Stage 3 reality check).

Works on one session in the loader's format, real or fake:
    rhythm speed and noise slope   from the resting spectrum (specparam / FOOOF)
    drop depth and drop onset      from mu-band power over time at C3 and C4

Electrode gain spread cannot be measured on a real person: the true signal
under each electrode is unknown.

Mu activity is read through a small Laplacian (the electrode minus the mean of
its four neighbours), which isolates the local sensorimotor rhythm from
activity shared across the scalp.

Drop depth is the *lateralised* drop: mu power on the side opposite the
imagined hand relative to the same electrode during the other hand's trials.
That is exactly what the simulator's `erd_depth` controls, and it is what a
left-versus-right decoder can use. It is smaller than the textbook ERD measured
against a pre-cue baseline, because real imagery lowers both sides somewhat.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import signal

from .channels import CHANNELS

_NEIGHBOURS = {"C3": ["FC3", "CP3", "C1", "C5"], "C4": ["FC4", "CP4", "C2", "C6"]}
MEASURED = ["mu_freq", "noise_slope", "erd_depth", "erd_onset"]


def _laplacian(x: np.ndarray, name: str) -> np.ndarray:
    """x has channels on axis -2."""
    centre = CHANNELS.index(name)
    around = [CHANNELS.index(c) for c in _NEIGHBOURS[name]]
    return x[..., centre, :] - x[..., around, :].mean(axis=-2)


def _fit_spectrum(freqs: np.ndarray, psd: np.ndarray, f_range=(3.0, 40.0)):
    """Return (aperiodic exponent, peaks as rows of [centre Hz, height log10, width Hz])."""
    from specparam import SpectralModel

    model = SpectralModel(peak_width_limits=(1.0, 8.0), max_n_peaks=6, min_peak_height=0.05, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(freqs, psd, list(f_range))
    return float(model.get_params("aperiodic", "exponent")), np.atleast_2d(model.get_params("peak"))


def measure_person(sess: dict, sfreq: float = 250.0, tmin: float = 0.5, mu_range=(7.0, 14.0)) -> dict:
    """sess: {"X": (n_trials, n_chans, n_times), "y", "rest": (n_chans, n_rest)} in µV."""
    out = {k: np.nan for k in MEASURED + ["mu_height"]}
    rest, X, y = sess["rest"].astype(np.float64), sess["X"].astype(np.float64), sess["y"]
    nper = int(4 * sfreq)

    # Noise slope: aperiodic exponent of the plain C3 / C4 resting spectrum.
    try:
        f, psd = signal.welch(rest[[CHANNELS.index("C3"), CHANNELS.index("C4")]], sfreq, nperseg=nper)
        out["noise_slope"], _ = _fit_spectrum(f, psd.mean(axis=0))
    except Exception:
        pass

    # Rhythm speed: tallest spectral peak in the mu range of the Laplacian resting spectrum.
    try:
        lap = np.stack([_laplacian(rest, "C3"), _laplacian(rest, "C4")])
        f, psd = signal.welch(lap, sfreq, nperseg=nper)
        _, peaks = _fit_spectrum(f, psd.mean(axis=0))
        peaks = peaks[(peaks[:, 0] >= mu_range[0]) & (peaks[:, 0] <= mu_range[1])] if peaks.size else peaks
        if len(peaks):
            best = peaks[np.argmax(peaks[:, 1])]
            out["mu_freq"], out["mu_height"] = float(best[0]), float(best[1])
    except Exception:
        pass

    # Drop depth and onset: mu-band power at C3 / C4 during the trials.
    centre = out["mu_freq"] if np.isfinite(out["mu_freq"]) else 10.5
    sos = signal.butter(4, (centre - 2.0, centre + 2.0), "bandpass", fs=sfreq, output="sos")
    lap = np.stack([_laplacian(X, "C3"), _laplacian(X, "C4")], axis=1)        # (n_trials, 2, n_times)
    power = signal.sosfiltfilt(sos, lap, axis=-1) ** 2
    edge = int(0.25 * sfreq)                                                  # drop filter edge effects
    power = power[..., edge:-edge]
    left, right = y == 0, y == 1
    if left.sum() < 5 or right.sum() < 5:
        return out

    # Lateralisation over time: C3 drops for the right hand, C4 for the left hand.
    win = int(0.25 * sfreq)
    smooth = lambda p: np.convolve(p, np.ones(win) / win, mode="valid")
    course = 0.5 * ((np.log(smooth(power[left, 0].mean(0))) - np.log(smooth(power[right, 0].mean(0))))
                    + (np.log(smooth(power[right, 1].mean(0))) - np.log(smooth(power[left, 1].mean(0)))))

    # Depth: the strongest one-second stretch, so a late onset does not dilute it.
    sec = int(1.0 * sfreq)
    plateau = np.convolve(course, np.ones(sec) / sec, mode="valid").max()
    out["erd_depth"] = float(1.0 - np.exp(-plateau))

    # Onset: when the lateralisation first reaches half of that plateau.
    if out["erd_depth"] >= 0.1:
        first = int(np.argmax(course >= 0.5 * plateau))
        out["erd_onset"] = float(tmin + (edge + first + win / 2) / sfreq)
    return out
