"""Realism measurements that work the same on real and fake people .

All take one person's session in the loader's format (X: trials x channels x time, µV, y: 0 left /
1 right). Network-window measures use the 0.5-3.5 s trials; drop measures use trials from 1.5 s
before the cue (`scripts/data_long_window.py` for real people, `cfg.tmin = -1.5` for fake people).
Nothing here is fitted.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from eegproj.channels import CHANNELS
from eegproj.measure import _laplacian
from scripts.sim_band_ablation import band_mask

SF = 250.0
COMMON_BANDS = {"2-7": (2.0, 7.0), "8-13": (8.0, 13.0), "15-30": (15.0, 30.0)}
MU = (8.0, 13.0)
SOS_MU = signal.butter(4, MU, "bandpass", fs=SF, output="sos")


def psd(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Welch (1 s Hann, half overlap) per trial, averaged over trials.
    Returns freqs, all-channel mean PSD, Laplacian C3/C4 mean PSD."""
    X = X.astype(np.float64)
    f, p = signal.welch(X, SF, nperseg=250, noverlap=125, axis=-1)
    lap = np.stack([_laplacian(X, "C3"), _laplacian(X, "C4")], axis=1)
    _, pl = signal.welch(lap, SF, nperseg=250, noverlap=125, axis=-1)
    return f, p.mean(axis=(0, 1)), pl.mean(axis=(0, 1))


def high_edge_curvature(f: np.ndarray, p: np.ndarray) -> float:
    """Mean log10 residual over 35-44 Hz from a straight log-log line fitted on 15-30 Hz.
    ~0 for a pass band flat to 45 Hz; negative when the filter bends the spectrum down early."""
    fit = (f >= 15) & (f <= 30)
    k = np.polyfit(np.log10(f[fit]), np.log10(p[fit]), 1)
    ev = (f >= 35) & (f <= 44)
    return float(np.mean(np.log10(p[ev]) - np.polyval(k, np.log10(f[ev]))))


def common_share(X: np.ndarray) -> dict[str, float]:
    """Per band: mean over channels of corr(channel, mean of all channels)^2, over all trials."""
    X = X.astype(np.float64)
    out = {}
    for name, (lo, hi) in COMMON_BANDS.items():
        m = band_mask(X.shape[-1], SF, lo, hi)
        B = np.fft.irfft(np.fft.rfft(X, axis=-1) * m, n=X.shape[-1], axis=-1)
        B = B.transpose(1, 0, 2).reshape(X.shape[1], -1)            # channels x (trials * time)
        B = B - B.mean(axis=1, keepdims=True)
        mean = B.mean(axis=0)
        r = (B @ mean) / (np.linalg.norm(B, axis=1) * np.linalg.norm(mean) + 1e-12)
        out[name] = float(np.mean(r ** 2))
    return out


def amplitude(X: np.ndarray) -> float:
    return float(X.astype(np.float64).std())


def drop_measures(Xl: np.ndarray, y: np.ndarray, tmin: float = -1.5) -> dict[str, float]:
    """Mu (8-13 Hz) power at Laplacian C3 / C4 against each trial's own pre-cue baseline.

    contra / ipsi: 1 - (task power / baseline power), trial-averaged, on the hemisphere opposite /
    on the same side as the imagined hand (C3 is contralateral to the right hand).
    sd_ratio: within-class SD across trials of log(task / baseline), contralateral over ipsilateral
    (> 1 when the contralateral drop itself varies from trial to trial).
    onset: when the lateralisation (contra vs ipsi, log power, 0.25 s smoothing, baseline-corrected)
    first reaches half of its strongest 1 s stretch; NaN when that stretch is a drop below 0.1.
    """
    t = tmin + np.arange(Xl.shape[-1]) / SF
    base, task = (t >= -1.25) & (t < -0.5), (t >= 1.5) & (t < 3.25)
    lap = np.stack([_laplacian(Xl.astype(np.float64), "C3"), _laplacian(Xl.astype(np.float64), "C4")], axis=1)
    pw = signal.sosfiltfilt(SOS_MU, lap, axis=-1) ** 2                       # trials x 2 x time
    pb, pt = pw[..., base].mean(-1), pw[..., task].mean(-1)                 # trials x 2
    left, right = y == 0, y == 1
    # (hemisphere index, trials) for contralateral and ipsilateral
    contra = [(0, right), (1, left)]
    ipsi = [(0, left), (1, right)]
    erd = lambda pairs: float(np.mean([1 - pt[m, h].mean() / pb[m, h].mean() for h, m in pairs]))
    sd = lambda pairs: float(np.mean([np.log(pt[m, h] / pb[m, h]).std(ddof=1) for h, m in pairs]))
    out = {"contra": erd(contra), "ipsi": erd(ipsi), "sd_contra": sd(contra), "sd_ipsi": sd(ipsi)}
    out["sd_ratio"] = out["sd_contra"] / out["sd_ipsi"]
    win = int(0.25 * SF)
    smooth = lambda p: np.convolve(p, np.ones(win) / win, mode="same")
    lp = lambda h, m: np.log(smooth(pw[m, h].mean(0)))
    course = 0.5 * ((lp(0, left) - lp(0, right)) + (lp(1, right) - lp(1, left)))
    course = course - course[base].mean()
    ok = (t >= 0) & (t < 3.25)
    plateau = float(np.convolve(course[ok], np.ones(int(SF)) / SF, mode="valid").max())
    out["lat_depth"] = float(1 - np.exp(-plateau))
    out["onset"] = float("nan")
    if out["lat_depth"] >= 0.1:
        idx = np.flatnonzero(ok & (course >= 0.5 * plateau))
        if len(idx):
            out["onset"] = float(t[idx[0]])
    return out


def person_metrics(X: np.ndarray, y: np.ndarray, Xl: np.ndarray | None = None) -> dict:
    f, p_all, p_lap = psd(X)
    out = {"amp_uv": amplitude(X), "curv_hi": high_edge_curvature(f, p_all),
           **{f"common_{k}": v for k, v in common_share(X).items()}}
    if Xl is not None:
        out.update({f"drop_{k}": v for k, v in drop_measures(Xl, y).items()})
    return out, f, p_all, p_lap
