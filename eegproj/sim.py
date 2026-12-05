"""Simulator: fake people whose differences ("dials") we set and therefore know.

This follows the method of PySimMIBCI (Galván et al. 2024): a mu rhythm in each
hemisphere's hand motor area on the fsaverage template head, projected to the
scalp through a forward model, with a power drop (ERD) in the hemisphere
opposite the imagined hand, plus 1/f background activity. It is rewritten here
because the original code targets MNE 1.3 and its own channel sets.

Differences from PySimMIBCI, all needed by the project guide:
  - the head model is built for our 26 channels with OpenBMI's nasion reference;
  - the ERD has an onset time and a ramp, so "when the rhythm drops" is a dial;
  - background activity comes from all cortical sources through the same
    forward model, so its spatial correlation is physical rather than assumed;
  - each electrode has its own gain;
  - an optional second rhythm (beta, ~16–26 Hz) in the same hand patches, with its own
    drop depth. It is off unless asked for (`beta_uv = 0`, `sample_dials(with_beta=None)`),
    and then the output is identical to the mu-only simulator.

Nothing here reads OpenBMI or Dreyer2023 data. Dial ranges are broad
literature-style values, so fake people are safe to reuse in every fold
(guide, leakage rules).

Output matches `eegproj.data.load_subject` for one session:
    X (n_trials, n_chans, n_times) float32 µV, y (0 = left, 1 = right),
    rest (n_chans, n_rest_times) float32 µV
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy import signal

from .channels import CHANNELS
from .data import PreprocConfig

# Head model


@dataclass(frozen=True)
class HeadModel:
    channels: list[str]
    topo_left: np.ndarray    # (n_chans,) scalp pattern of the left-hemisphere hand patch, peak = 1
    topo_right: np.ndarray   # same for the right hemisphere
    bg_mix: np.ndarray       # (n_chans, n_chans) mixes independent 1/f signals into background activity


def build_head_model(channels: list[str] = CHANNELS, patch_mm: float = 30.0,
                     cache_dir: str | Path = "cache") -> HeadModel:
    """Forward model on fsaverage for `channels`; computed once (about 30 s) and cached.

    Signals are referenced to the nasion, as OpenBMI was recorded.
    patch_mm:  size of each hand-area source patch, grown from the centre of the
               precentral gyrus as in PySimMIBCI.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"headmodel_{len(channels)}ch_nasion_{int(patch_mm)}mm.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if list(z["channels"]) == list(channels):
            return HeadModel(list(channels), z["topo_left"], z["topo_right"], z["bg_mix"])

    import os

    import mne

    fs_dir = str(mne.datasets.fetch_fsaverage(verbose="ERROR"))
    subjects_dir = os.path.dirname(fs_dir)
    std = mne.channels.make_standard_montage("standard_1005").get_positions()
    ch_pos = {c: std["ch_pos"][c] for c in channels}
    ch_pos["_nasion"] = std["nasion"]  # extra electrode so we can re-reference to it
    montage = mne.channels.make_dig_montage(ch_pos, nasion=std["nasion"], lpa=std["lpa"], rpa=std["rpa"],
                                            coord_frame=std["coord_frame"])
    info = mne.create_info(list(channels) + ["_nasion"], 250.0, "eeg")
    info.set_montage(montage)
    fwd = mne.make_forward_solution(
        info, trans="fsaverage", src=os.path.join(fs_dir, "bem", "fsaverage-ico-5-src.fif"),
        bem=os.path.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif"),
        eeg=True, meg=False, mindist=5.0, verbose="ERROR")
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose="ERROR")
    gain = fwd["sol"]["data"]                       # (n_chans + 1, n_sources)
    gain = gain[:-1] - gain[-1:]                    # re-reference to the nasion electrode

    src = fwd["src"]

    def patch_topo(hemi: str) -> np.ndarray:
        label = mne.read_labels_from_annot("fsaverage", "aparc.a2009s", regexp=f"G_precentral-{hemi}",
                                           subjects_dir=subjects_dir, verbose="ERROR")[0]
        label = mne.label.select_sources("fsaverage", label, location="center", extent=patch_mm,
                                         subjects_dir=subjects_dir)
        h = 0 if hemi == "lh" else 1
        verts = np.intersect1d(label.vertices, src[h]["vertno"])
        cols = np.searchsorted(src[h]["vertno"], verts) + (0 if h == 0 else len(src[0]["vertno"]))
        topo = gain[:, cols].sum(axis=1)
        return topo / np.abs(topo).max()

    topo_left, topo_right = patch_topo("lh"), patch_topo("rh")

    # Background: every cortical source carries independent activity with the
    # same spectrum, so the scalp covariance is gain @ gain.T. Scale it so the
    # average channel has unit variance, then take a square root for mixing.
    cov = gain @ gain.T
    cov /= np.mean(np.diag(cov))
    w, v = np.linalg.eigh(cov)
    bg_mix = (v * np.sqrt(np.clip(w, 0, None))) @ v.T

    np.savez(path, channels=np.array(channels), topo_left=topo_left, topo_right=topo_right, bg_mix=bg_mix)
    return HeadModel(list(channels), topo_left, topo_right, bg_mix)


# Dials


@dataclass(frozen=True)
class Dials:
    """One fake person. The first five are the guide's dials; defaults are typical values."""
    mu_freq: float = 10.5      # Hz, rhythm speed (mu peak frequency)
    erd_depth: float = 0.5     # fraction of mu power lost opposite the imagined hand (0 = no drop)
    erd_onset: float = 0.75    # s after the cue at which the drop is half complete
    noise_slope: float = 1.2   # aperiodic exponent: background power falls as 1 / f**slope
    gain_sd: float = 0.1       # spread of per-electrode gain (sd of log gain)
    # Settings that are not swept by the dial test but vary between fake people in training data.
    mu_uv: float = 3.0         # µV rms of the resting mu rhythm at its strongest electrode
    mu_bw: float = 2.0         # Hz, width of the mu peak
    bg_psd10: float = 1.0      # µV²/Hz of background at 10 Hz on an average channel (slope pivots here)
    erd_ramp: float = 0.5      # s, time the drop takes to develop
    sensor_uv: float = 0.3     # µV rms of white amplifier noise
    # Second rhythm (beta). Off by default (beta_uv = 0): the output is then exactly that of the
    # mu-only simulator. Same hand patch as mu; the drop shares mu's onset, ramp and side.
    beta_uv: float = 0.0       # µV rms of the resting beta rhythm at its strongest electrode
    beta_freq: float = 20.0    # Hz, beta peak frequency
    beta_bw: float = 4.0       # Hz, width of the beta peak
    beta_erd_depth: float = 0.5  # fraction of beta power lost opposite the imagined hand

    def as_dict(self) -> dict:
        return asdict(self)


# Broad ranges, not fitted to any dataset. (low, high, "uniform" | "log")
DIAL_RANGES: dict[str, tuple[float, float, str]] = {
    "mu_freq": (8.0, 13.0, "uniform"),
    "erd_depth": (0.0, 0.8, "uniform"),
    "erd_onset": (0.3, 2.0, "uniform"),
    "noise_slope": (0.5, 2.0, "uniform"),
    "gain_sd": (0.0, 0.3, "uniform"),
    "mu_uv": (1.5, 6.0, "log"),
    "mu_bw": (1.5, 3.0, "uniform"),
    "bg_psd10": (0.5, 2.0, "log"),
}
MAIN_DIALS = ["mu_freq", "erd_depth", "erd_onset", "noise_slope", "gain_sd"]

# Beta dials, drawn only when asked for (sample_dials(with_beta=...)). Literature-style, not fitted
# to OpenBMI; fixed before any comparison with real spectra.
BETA_RANGES: dict[str, tuple[float, float, str]] = {
    "beta_freq": (16.0, 26.0, "uniform"),
    "beta_uv": (0.5, 3.0, "log"),
    "beta_erd_depth": (0.0, 0.8, "uniform"),
}
BETA_DIALS = list(BETA_RANGES)
BETA_LINK_FACTOR = (0.5, 1.0)   # "linked": beta_erd_depth = erd_depth * U(0.5, 1.0)


def _draw(rng: np.random.Generator, lo: float, hi: float, kind: str) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))) if kind == "log" else rng.uniform(lo, hi))


def sample_dials(rng: np.random.Generator, only: list[str] | None = None, base: Dials = Dials(),
                 with_beta: str | None = None) -> Dials:
    """Draw dials from DIAL_RANGES. `only` restricts which ones vary; the rest stay at `base`.

    with_beta: None (default) leaves the beta rhythm off, exactly as before it existed.
               "independent" also draws the BETA_RANGES dials; "linked" draws beta_freq and beta_uv
               the same way but sets beta_erd_depth = erd_depth * U(BETA_LINK_FACTOR).
    The beta dials come from a child generator spawned after the old draws. Spawning does not
    advance `rng`, so every other dial, and everything `simulate_person` later draws from `rng`,
    is unchanged.
    """
    out = {}
    for name, (lo, hi, kind) in DIAL_RANGES.items():
        if only is not None and name not in only:
            continue
        out[name] = _draw(rng, lo, hi, kind)
    if with_beta is not None:
        if with_beta not in ("independent", "linked"):
            raise ValueError(with_beta)
        child = rng.spawn(1)[0]
        for name, (lo, hi, kind) in BETA_RANGES.items():
            out[name] = _draw(child, lo, hi, kind)
        if with_beta == "linked":
            mu_depth = out.get("erd_depth", base.erd_depth)
            out["beta_erd_depth"] = mu_depth * float(child.uniform(*BETA_LINK_FACTOR))
    return replace(base, **out)


# Signal generation

# One simulated trial: quiet period, cue, imagery, short gap. Only the window
# PreprocConfig asks for (0.5–3.5 s after the cue) is kept, as for real data.
_PRE_CUE = 2.0
_IMAGERY = 4.0
_POST = 1.0


def _powerlaw(rng: np.random.Generator, n_signals: int, n_times: int, sfreq: float, slope: float,
              psd_at_10hz: float, f_floor: float = 0.5) -> np.ndarray:
    """Gaussian signals whose one-sided PSD is psd_at_10hz * (f / 10)**-slope (flat below f_floor)."""
    freqs = np.fft.rfftfreq(n_times, 1.0 / sfreq)
    psd = psd_at_10hz * (np.maximum(freqs, f_floor) / 10.0) ** (-slope)
    psd[0] = 0.0
    amp = np.sqrt(psd * sfreq * n_times / 2.0)
    spec = amp * (rng.standard_normal((n_signals, len(freqs))) + 1j * rng.standard_normal((n_signals, len(freqs))))
    return np.fft.irfft(spec / np.sqrt(2.0), n=n_times, axis=-1)


def _mu_carrier(rng: np.random.Generator, n_times: int, sfreq: float, freq: float, bw: float) -> np.ndarray:
    """Unit-rms narrow-band noise centred on `freq`, as in PySimMIBCI."""
    sos = signal.butter(2, (freq - bw / 2, freq + bw / 2), "bandpass", fs=sfreq, output="sos")
    x = signal.sosfiltfilt(sos, rng.standard_normal(n_times))
    return x / x.std()


@dataclass(frozen=True)
class Realism:
    """Optional realism fixes . Every field defaults to off, and with all
    of them off `simulate_person` runs the original code path and gives byte-identical output
    (`scripts/sim_golden_check.py`, `tests/test_sim_realism.py`). Their random numbers come from side
    generators keyed on the person's seed (`_side_rng`), so they never move the original draws and
    each fix draws the same numbers whether or not the others are on.

    filter       "butter" (original 4th-order Butterworth, zero phase) or "mne": the same MNE FIR
                 band-pass the real-data loader applies (`raw.filter(l_freq, h_freq)` defaults).
    common_psd   (freqs Hz, one-sided PSD µV²/Hz) of a signal added identically to every electrode
                 before the electrode gains (e.g. activity at the nasion reference). None = off.
    depth_cv     trial-to-trial coefficient of variation of the drop depth (gamma-distributed factor
                 with mean 1; each trial's depth is clipped to [0, 0.95]). 0 = every trial identical.
    onset_sd     s, trial-to-trial SD of the drop onset (normal; clipped to [0.1, 3.5] s). 0 = off.
    ipsi_frac    drop in the hemisphere on the same side as the imagined hand, as a fraction of the
                 opposite-side drop, same timing. 0 = off.
    common_unit_gain  if True, the common signal is added after the electrode gains, so it is exactly
                 the same on every electrode (B2u). False = before the gains (B2).
    """
    filter: str = "butter"
    common_psd: tuple | None = None
    depth_cv: float = 0.0
    onset_sd: float = 0.0
    ipsi_frac: float = 0.0
    common_unit_gain: bool = False

    def is_default(self) -> bool:
        return (self.filter == "butter" and self.common_psd is None and self.depth_cv == 0
                and self.onset_sd == 0 and self.ipsi_frac == 0 and not self.common_unit_gain)


_SIDE = {"common": 1, "trials": 2}


def _side_rng(rng: np.random.Generator, tag: str) -> np.random.Generator:
    """A generator keyed on rng's seed (entropy and spawn key) and a fix's tag. It does not draw from
    or spawn on rng, so the original stream is untouched."""
    ss = rng.bit_generator.seed_seq
    return np.random.default_rng([*np.atleast_1d(ss.entropy).tolist(), *ss.spawn_key, 0x5EED, _SIDE[tag]])


def _coloured(rng: np.random.Generator, n_times: int, sfreq: float, freqs: np.ndarray, psd: np.ndarray) -> np.ndarray:
    """One Gaussian signal with the given one-sided PSD (log-interpolated; flat beyond the ends)."""
    f = np.fft.rfftfreq(n_times, 1.0 / sfreq)
    freqs, psd = np.asarray(freqs, float), np.maximum(np.asarray(psd, float), 1e-12)
    target = np.exp(np.interp(f, freqs, np.log(psd)))
    target[0] = 0.0
    amp = np.sqrt(target * sfreq * n_times / 2.0)
    spec = amp * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
    return np.fft.irfft(spec / np.sqrt(2.0), n=n_times)


def simulate_person(dials: Dials, head: HeadModel, n_trials: int = 200, rest_seconds: float = 60.0,
                    seed: int | np.random.Generator = 0, cfg: PreprocConfig = PreprocConfig(),
                    realism: Realism = Realism()) -> dict:
    """Simulate one session for one fake person. Returns {"X", "y", "rest", "dials", "gain"}.
    `realism`: optional fixes, all off by default (see `Realism`)."""
    rng = np.random.default_rng(seed)
    sfreq = cfg.sfreq
    n_chans = len(head.channels)
    trial_len = int(round((_PRE_CUE + _IMAGERY + _POST) * sfreq))
    n_rest = int(round(rest_seconds * sfreq))
    pad = int(round(2.0 * sfreq))                       # filter edge margin at both ends
    n_total = pad + n_rest + n_trials * trial_len + pad

    y = rng.permutation(np.arange(n_trials) % 2).astype(np.int64)   # balanced, 0 = left, 1 = right
    cue = pad + n_rest + np.arange(n_trials) * trial_len + int(round(_PRE_CUE * sfreq))

    # Mu power envelope per hemisphere: 1 at rest, dropping to (1 - depth) in the
    # hemisphere opposite the imagined hand, from `erd_onset` after the cue until imagery ends.
    t = np.arange(trial_len) / sfreq - _PRE_CUE
    k = 4.0 / max(dials.erd_ramp, 1e-3)                 # logistic steepness: ~ramp seconds from 12% to 88%
    drop = 1.0 / (1.0 + np.exp(-k * (t - dials.erd_onset))) - 1.0 / (1.0 + np.exp(-k * (t - _IMAGERY)))
    shape = np.clip(drop, 0.0, 1.0)
    drop = shape * dials.erd_depth

    def envelope(trial_power: np.ndarray) -> np.ndarray:
        power = np.ones((2, n_total))                   # row 0 = left hemisphere, row 1 = right hemisphere
        for i in range(n_trials):
            start = cue[i] - int(round(_PRE_CUE * sfreq))
            hemi = 1 - y[i]                             # left hand -> right hemisphere, and vice versa
            power[hemi, start:start + trial_len] = trial_power
        return power

    def varied_envelope() -> np.ndarray:
        """Realism fixes: each trial its own depth and onset; optional same-side drop."""
        side = _side_rng(rng, "trials")
        cv, sd = realism.depth_cv, realism.onset_sd
        factor = side.gamma(1.0 / cv ** 2, cv ** 2, n_trials) if cv > 0 else np.ones(n_trials)
        jitter = side.standard_normal(n_trials) * sd if sd > 0 else np.zeros(n_trials)
        power = np.ones((2, n_total))
        for i in range(n_trials):
            depth_i = float(np.clip(dials.erd_depth * factor[i], 0.0, 0.95))
            onset_i = float(np.clip(dials.erd_onset + jitter[i], 0.1, 3.5))
            sh = np.clip(1.0 / (1.0 + np.exp(-k * (t - onset_i))) - 1.0 / (1.0 + np.exp(-k * (t - _IMAGERY))), 0, 1)
            start = cue[i] - int(round(_PRE_CUE * sfreq))
            contra = 1 - y[i]
            power[contra, start:start + trial_len] = 1.0 - depth_i * sh
            if realism.ipsi_frac > 0:
                power[1 - contra, start:start + trial_len] = 1.0 - realism.ipsi_frac * depth_i * sh
        return power

    trial_fix = realism.depth_cv > 0 or realism.onset_sd > 0 or realism.ipsi_frac > 0
    mu = np.stack([_mu_carrier(rng, n_total, sfreq, dials.mu_freq, dials.mu_bw) for _ in range(2)])
    mu *= dials.mu_uv * np.sqrt(varied_envelope() if trial_fix else envelope(1.0 - drop))
    data = np.outer(head.topo_left, mu[0]) + np.outer(head.topo_right, mu[1])

    # Beta: same patch and drop timing as mu, its own frequency, strength and depth. Its carriers
    # come from a spawned child generator, so the draws below are the same with or without beta.
    if dials.beta_uv > 0:
        beta_rng = rng.spawn(1)[0]
        beta = np.stack([_mu_carrier(beta_rng, n_total, sfreq, dials.beta_freq, dials.beta_bw) for _ in range(2)])
        beta *= dials.beta_uv * np.sqrt(envelope(1.0 - shape * dials.beta_erd_depth))
        data += np.outer(head.topo_left, beta[0]) + np.outer(head.topo_right, beta[1])


    data += head.bg_mix @ _powerlaw(rng, n_chans, n_total, sfreq, dials.noise_slope, dials.bg_psd10)
    data += dials.sensor_uv * rng.standard_normal((n_chans, n_total))
    common = None
    if realism.common_psd is not None:
        freqs, psd = realism.common_psd
        common = _coloured(_side_rng(rng, "common"), n_total, sfreq, freqs, psd)[None, :]
        if not realism.common_unit_gain:
            data += common

    gain = np.exp(dials.gain_sd * rng.standard_normal(n_chans))
    data *= gain[:, None]
    if common is not None and realism.common_unit_gain:
        data += common

    if cfg.car:
        data -= data.mean(axis=0, keepdims=True)
    if realism.filter == "mne" and (cfg.l_freq is not None or cfg.h_freq is not None):
        import mne
        data = mne.filter.filter_data(data, sfreq, cfg.l_freq, cfg.h_freq, verbose="ERROR")
    elif realism.filter != "butter":
        raise ValueError(realism.filter)
    elif cfg.l_freq is not None or cfg.h_freq is not None:
        band = (cfg.l_freq or 0.0, cfg.h_freq or sfreq / 2)
        kind = "bandpass" if cfg.l_freq and cfg.h_freq else ("highpass" if cfg.l_freq else "lowpass")
        wn = band if kind == "bandpass" else (band[0] if kind == "highpass" else band[1])
        data = signal.sosfiltfilt(signal.butter(4, wn, kind, fs=sfreq, output="sos"), data, axis=-1)

    a = int(round(cfg.tmin * sfreq))
    n_times = int(round((cfg.tmax - cfg.tmin) * sfreq))
    X = np.stack([data[:, c + a:c + a + n_times] for c in cue]).astype(np.float32)
    rest = data[:, pad:pad + n_rest].astype(np.float32)
    return {"X": X, "y": y, "rest": rest, "dials": dials, "gain": gain.astype(np.float32)}
