"""A2 descriptive diagnostic: where and when does the slow (< 1 Hz) left/right difference sit on real people?

Real people, session 2 (the session the frozen networks are tested on), trials from 1.5 s before to
3.5 s after the cue (`scripts/data_long_window.py`, 26 channels; `scripts/data_eye_channels.py`,
channels near the eyes). Nothing is fitted; nothing feeds a network or the simulator.

Per person and channel: the trial mean over the network window (0.5-3.5 s; this is what the < 1 Hz
band of a 3 s trial mostly holds), averaged over left-hand trials minus right-hand trials. Mirror
pairs (left channel, right channel) are combined into an antisymmetric part a = (d_left - d_right)/2,
the part a horizontal eye movement or a lateralised brain potential would produce. Pairs are listed
from the eyes backwards. Time courses: the same difference, low-passed at 2 Hz and baseline-corrected
on -1.5 to -0.5 s, from -1.5 to 3.5 s.

    python -m scripts.eye_slow_difference        # -> results/overnight/A2_slow_difference/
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
from eegproj.data import load_subject
from eegproj.folds import ALL_SUBJECTS
from scripts.data_long_window import LONG

OUT = Path("results/overnight/A2_slow_difference")
SF = 250.0
T = LONG.tmin + np.arange(int(round((LONG.tmax - LONG.tmin) * SF))) / SF
WIN = (T >= 0.5) & (T < 3.5)
BASE = (T >= -1.5) & (T < -0.5)
PAIRS = [("Fp1", "Fp2"), ("AF7", "AF8"), ("F9", "F10"), ("F7", "F8"), ("F3", "F4"), ("FC5", "FC6"),
         ("FC3", "FC4"), ("FC1", "FC2"), ("C5", "C6"), ("C3", "C4"), ("C1", "C2"), ("CP5", "CP6"),
         ("CP3", "CP4"), ("CP1", "CP2"), ("P3", "P4")]
COURSES = [("F9", "F10"), ("F7", "F8"), ("F3", "F4"), ("C3", "C4"), ("P3", "P4")]
SOS = signal.butter(4, 2.0, "lowpass", fs=SF, output="sos")


def person(s: int) -> tuple[dict, dict, float]:
    d = load_subject(s, LONG)["2"]
    z = np.load(Path("cache") / f"eyechan_s{s:02d}.npz")
    eye_names = list(z["channels"])
    Xe, ye = z["2/X"].astype(np.float64), z["2/y"]
    X, y = d["X"].astype(np.float64), d["y"]
    assert (ye == y).all() and len(ye) == len(y)
    # same pipeline check: the eye loader's C3 equals the main loader's C3
    check = float(np.abs(Xe[:, eye_names.index("C3")] - X[:, CHANNELS.index("C3")]).max())
    chans = {**{c: X[:, i] for i, c in enumerate(CHANNELS)},
             **{c: Xe[:, i] for i, c in enumerate(eye_names) if c not in CHANNELS}}
    left, right = y == 0, y == 1
    dc = {c: float(v[left][:, WIN].mean() - v[right][:, WIN].mean()) for c, v in chans.items()}
    course = {}
    for c, v in chans.items():
        lp = signal.sosfiltfilt(SOS, v, axis=-1)
        lp = lp - lp[:, BASE].mean(axis=-1, keepdims=True)
        course[c] = lp[left].mean(0) - lp[right].mean(0)
    return dc, course, check


def tstat(x: np.ndarray) -> np.ndarray:
    return x.mean(0) / (x.std(0, ddof=1) / np.sqrt(len(x)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dcs, courses, checks = [], [], []
    for s in ALL_SUBJECTS:
        dc, course, check = person(s)
        dcs.append(dc)
        courses.append(course)
        checks.append(check)
    res = {"n_people": len(dcs), "max_abs_diff_eye_loader_vs_cache_C3_uV": float(max(checks)), "pairs": {}}
    for l, r in PAIRS:
        a = np.array([(d[l] - d[r]) / 2 for d in dcs])
        res["pairs"][f"{l}/{r}"] = {"mean_uV": float(a.mean()), "abs_mean_uV": float(abs(a.mean())),
                                    "t": float(tstat(a[:, None])[0]), "people_positive": int((a > 0).sum())}
    vert = np.array([(d["Fp1"] + d["Fp2"]) / 2 for d in dcs])
    res["vertical_Fp_mean_uV"] = {"mean_uV": float(vert.mean()), "t": float(tstat(vert[:, None])[0])}
    res["courses"] = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    names = [f"{l}/{r}" for l, r in PAIRS]
    vals = [res["pairs"][n]["mean_uV"] for n in names]
    axes[0].bar(range(len(names)), vals, color="#2a78d6")
    axes[0].set_xticks(range(len(names)), names, rotation=60, fontsize=8)
    axes[0].set_ylabel("left − right trials, antisymmetric part (µV)")
    axes[0].set_title("Window mean (0.5–3.5 s), 54 people, mean")
    axes[0].axhline(0, color="k", lw=0.5)
    for l, r in COURSES:
        a = np.array([(c[l] - c[r]) / 2 for c in courses])
        m, se = a.mean(0), a.std(0, ddof=1) / np.sqrt(len(a))
        t = m / se
        sig = np.flatnonzero((T > 0) & (np.abs(t) > 3))
        onset = None
        for i in sig:                                    # first run of >= 100 ms with |t| > 3
            if np.all(np.abs(t[i:i + 25]) > 3) and i + 25 <= len(t):
                onset = float(T[i])
                break
        res["courses"][f"{l}/{r}"] = {"onset_s_t_gt_3_for_100ms": onset,
                                      "mean_0p5_3p5_uV": float(m[WIN].mean()), "peak_abs_uV": float(np.abs(m).max()),
                                      "peak_time_s": float(T[np.argmax(np.abs(m))])}
        axes[1].plot(T, m, label=f"{l}/{r}")
        axes[1].fill_between(T, m - se, m + se, alpha=0.2)
    axes[1].axvline(0, color="k", lw=0.5)
    axes[1].axvspan(0.5, 3.5, color="0.9", zorder=-1)
    axes[1].set_xlabel("s after cue (grey: network window)")
    axes[1].set_title("Antisymmetric left − right difference, < 2 Hz")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "slow_difference.png", dpi=130)
    (OUT / "slow_difference.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
