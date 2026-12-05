"""Pre-registered look-don't-tune check: is the simulated beta bump the right size and place?

Criterion fixed before this script was run. Compares resting
spectra at C3 (plain and Laplacian) of
    real people   session-2 rest of all 54 OpenBMI people (60 s each, from cache/)
    fake, no beta the 100 realism-check dial sets (seeds 0-99), 60 s of rest each
    fake, beta    the same people with the beta dials switched on ("independent" draws)
PASS needs all three on Laplacian C3 (fake with beta vs real):
    (i)   fake median beta-peak frequency inside the real 25th-75th percentile
    (ii)  fake median beta-peak height inside the real 25th-75th percentile
    (iii) share of people with a detected beta peak within 25 percentage points of the real share
The result is reported, never used to move the dial ranges.

    python -m scripts.sim_beta_spectra            # -> results/beta_spectra/
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from eegproj.channels import CHANNELS
from eegproj.checkpoint import load_checkpoint
from eegproj.data import PreprocConfig, load_subjects
from eegproj.measure import _fit_spectrum, _laplacian
from eegproj.sim import build_head_model, sample_dials, simulate_person

OUT = Path("results/beta_spectra")
C3 = CHANNELS.index("C3")
SFREQ, NPER = 250.0, 1000                  # Welch, 4 s windows
BETA_PEAK = (14.0, 30.0)                   # a "beta peak" is the tallest specparam peak centred here
# Reference palette, categorical slots 1-3 in fixed order (validator not run: no node on this machine).
COLORS = {"real": "#2a78d6", "fake_nobeta": "#eb6834", "fake_beta": "#1baf7a"}
NAMES = {"real": "54 real people", "fake_nobeta": "100 fake people, no beta", "fake_beta": "same 100, beta on"}


def spectra(rest: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """rest (n_chans, n_times) -> freqs, plain C3 PSD, Laplacian C3 PSD."""
    rest = rest.astype(np.float64)
    f, plain = signal.welch(rest[C3], SFREQ, nperseg=NPER)
    _, lap = signal.welch(_laplacian(rest, "C3"), SFREQ, nperseg=NPER)
    return f, plain, lap


def beta_peak(f: np.ndarray, psd: np.ndarray) -> tuple[float, float]:
    """(centre Hz, height log10 above aperiodic) of the tallest 14-30 Hz peak, or (nan, nan)."""
    try:
        _, peaks = _fit_spectrum(f, psd)
    except Exception:
        return np.nan, np.nan
    if peaks.size == 0 or np.isnan(peaks).all():
        return np.nan, np.nan
    peaks = peaks[(peaks[:, 0] >= BETA_PEAK[0]) & (peaks[:, 0] <= BETA_PEAK[1])]
    if not len(peaks):
        return np.nan, np.nan
    best = peaks[np.argmax(peaks[:, 1])]
    return float(best[0]), float(best[1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_checkpoint("results/eegnet_dev/ckpt/dev0_rep0.pt", "cpu")[2]
    pre = PreprocConfig(**meta["preproc"])
    head = build_head_model()

    groups: dict[str, list] = {k: [] for k in COLORS}
    for s, d in load_subjects(range(1, 55), pre).items():
        groups["real"].append(spectra(d["2"]["rest"]))
    for i in range(100):
        for key, flag in (("fake_nobeta", None), ("fake_beta", "independent")):
            rng = np.random.default_rng(i)
            dials = sample_dials(rng, with_beta=flag)
            p = simulate_person(dials, head, n_trials=2, rest_seconds=60.0, seed=rng, cfg=pre)
            groups[key].append(spectra(p["rest"]))

    f = groups["real"][0][0]
    stats, peaks = {}, {}
    for key, rows in groups.items():
        plain = np.array([r[1] for r in rows])
        lap = np.array([r[2] for r in rows])
        pk_lap = np.array([beta_peak(f, x) for x in lap])
        pk_plain = np.array([beta_peak(f, x) for x in plain])
        peaks[key] = {"plain": plain, "lap": lap, "pk_lap": pk_lap, "pk_plain": pk_plain}
        stats[key] = {}
        for where, pk in (("laplacian", pk_lap), ("plain", pk_plain)):
            found = ~np.isnan(pk[:, 0])
            q = lambda a: [float(v) for v in np.percentile(a, [25, 50, 75])] if len(a) else [np.nan] * 3
            stats[key][where] = {"n": int(len(pk)), "share_with_peak": float(found.mean()),
                                 "freq_q25_q50_q75": q(pk[found, 0]), "height_q25_q50_q75": q(pk[found, 1])}

    real, fake = stats["real"]["laplacian"], stats["fake_beta"]["laplacian"]
    within = lambda v, q: bool(q[0] <= v <= q[2])
    verdict = {
        "place": within(fake["freq_q25_q50_q75"][1], real["freq_q25_q50_q75"]),
        "size": within(fake["height_q25_q50_q75"][1], real["height_q25_q50_q75"]),
        "how_common": bool(abs(fake["share_with_peak"] - real["share_with_peak"]) <= 0.25),
    }
    verdict["PASS"] = all(verdict.values())
    (OUT / "beta_spectra.json").write_text(json.dumps({"stats": stats, "verdict": verdict}, indent=2))

    # Figure: spectra at plain and Laplacian C3; beta-peak frequency and height per group.
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    m = (f >= 1) & (f <= 45)
    for ax, where, title in ((axes[0, 0], "plain", "Plain C3 (not scored)"),
                             (axes[0, 1], "lap", "Laplacian C3 (scored)")):
        ax.axvspan(16, 26, color="#888888", alpha=0.08, linewidth=0)
        for key in COLORS:
            q1, med, q3 = np.percentile(peaks[key][where], [25, 50, 75], axis=0)
            ax.fill_between(f[m], q1[m], q3[m], color=COLORS[key], alpha=0.15, linewidth=0)
            ax.loglog(f[m], med[m], color=COLORS[key], linewidth=2, label=NAMES[key])
        ax.set_xticks([1, 2, 5, 10, 20, 40], ["1", "2", "5", "10", "20", "40"])
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Resting power (µV²/Hz)")
        ax.set_title(f"{title}\nmedian and middle half; grey band = simulated beta range (16–26 Hz)", fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=9, title="below 16 Hz the no-beta curve lies under the beta-on one",
                      title_fontsize=8)
    for ax, col, label in ((axes[1, 0], 0, "Beta-peak frequency (Hz)"),
                           (axes[1, 1], 1, "Beta-peak height (log10 above 1/f fit)")):
        for j, key in enumerate(COLORS):
            pk = peaks[key]["pk_lap"]
            v = pk[~np.isnan(pk[:, 0]), col]
            x = j + np.random.default_rng(0).uniform(-0.15, 0.15, len(v))
            ax.scatter(x, v, s=14, color=COLORS[key], alpha=0.6, linewidths=0)
            if len(v):
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                ax.plot([j - 0.3, j + 0.3], [med, med], color="#333333", linewidth=2)
                ax.plot([j - 0.25, j + 0.25], [q1, q1], color="#333333", linewidth=0.8)
                ax.plot([j - 0.25, j + 0.25], [q3, q3], color="#333333", linewidth=0.8)
        ax.set_xticks(range(3), [f"{NAMES[k]}\n({100 * stats[k]['laplacian']['share_with_peak']:.0f}% have a peak)"
                                 for k in COLORS], fontsize=8)
        ax.set_ylabel(label)
        ax.set_title("Laplacian C3, people with a 14–30 Hz peak (bars: quartiles)", fontsize=10)
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Beta check (pre-registered, look-don't-tune): "
                 + ("PASS" if verdict["PASS"] else "FAIL — " + ", ".join(k for k, v in verdict.items()
                                                                           if k != "PASS" and not v)),
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "beta_spectra.png", dpi=130)

    for key in COLORS:
        for where in ("laplacian", "plain"):
            s = stats[key][where]
            print(f"{NAMES[key]:28s} {where:9s} peak in {100 * s['share_with_peak']:3.0f}%  "
                  f"freq q25/50/75 {np.round(s['freq_q25_q50_q75'], 1)}  "
                  f"height {np.round(s['height_q25_q50_q75'], 3)}")
    print("verdict:", verdict, f"\n-> {OUT}/beta_spectra.png, beta_spectra.json")


if __name__ == "__main__":
    main()
