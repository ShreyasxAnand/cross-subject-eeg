"""Figures for the dial test and its reality check."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dialtest import LABELS
from .measure import MEASURED
from .sim import Dials

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
BLUE, BLUE_BAND, ORANGE = "#2a78d6", "#cde2fb", "#eb6834"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=3, color=GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def plot_dial_curves(df: pd.DataFrame, summary: pd.DataFrame, path, base: Dials = Dials(),
                     title: str = "Dial test: frozen EEGNet (trained on real people) scored on fake people"):
    """One panel per dial, largest fall first. Line = mean over repeats, band = ±1 sd."""
    dials = list(summary["dial"])
    fig, axes = plt.subplots(1, len(dials), figsize=(3.3 * len(dials), 3.6), sharey=True, facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, dial in zip(axes, dials):
        g = df[df["dial"] == dial].groupby("value")["acc"]
        x, mean, sd = g.mean().index.values, g.mean().values, g.std().values
        _style(ax)
        ax.axhline(0.5, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.fill_between(x, mean - sd, mean + sd, color=BLUE_BAND, linewidth=0)
        ax.plot(x, mean, color=BLUE, linewidth=2, marker="o", markersize=5.5,
                markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.axvline(getattr(base, dial), color=GRID, linewidth=1, zorder=0)
        ax.annotate("typical", (getattr(base, dial), 0.985), xycoords=("data", "axes fraction"),
                    ha="center", va="top", fontsize=8, color=INK2, backgroundcolor=SURFACE)
        fall = float(summary.loc[summary["dial"] == dial, "fall"].iloc[0])
        ax.set_title(f"falls {100 * fall:.0f} points", loc="left", fontsize=10.5, color=INK, pad=6)
        ax.set_xlabel(LABELS[dial], fontsize=9.5, color=INK2)
        ax.set_ylim(0.4, 1.0)
    axes[0].set_ylabel("Accuracy", fontsize=9.5, color=INK2)
    axes[0].annotate("chance", (1.0, 0.5), xycoords=("axes fraction", "data"), xytext=(-3, 3),
                     textcoords="offset points", ha="right", fontsize=8, color=INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK, y=1.03)
    _save(fig, path)


def plot_reality(real: pd.DataFrame, curves: pd.DataFrame, rho: dict, path,
                 title: str = "Reality check: each real person's measured dial against EEGNet's accuracy on them"):
    """Real people (dots) with the dial-test curve from fake people drawn over them."""
    fig, axes = plt.subplots(1, len(MEASURED), figsize=(3.6 * len(MEASURED), 3.7), sharey=True, facecolor=SURFACE)
    for ax, dial in zip(axes, MEASURED):
        _style(ax)
        ax.axhline(0.5, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ok = real[dial].notna()
        ax.scatter(real.loc[ok, dial], real.loc[ok, "acc"], s=30, color=BLUE, edgecolor=SURFACE, linewidth=1.2,
                   label="Real people (one dot each)", zorder=3)
        g = curves[curves["dial"] == dial].groupby("value")["acc"].mean()
        ax.plot(g.index.values, g.values, color=ORANGE, linewidth=2, label="Fake people (dial test)", zorder=2)
        ax.set_title(f"rank correlation {rho[dial][0]:+.2f}  (n = {int(ok.sum())})", loc="left", fontsize=10.5,
                     color=INK, pad=6)
        # Many people can share the earliest value the trial window lets us measure: mark that floor.
        floor = real.loc[ok, dial].min()
        at_floor = int((real.loc[ok, dial] < floor + 0.02).sum())
        if at_floor >= 5:
            ax.annotate(f"{at_floor} people at or before\nthe earliest measurable value", (floor, 0.43),
                        xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK2, va="bottom")
        ax.set_xlabel(LABELS[dial].replace("(", "measured (", 1) if "(" in LABELS[dial] else LABELS[dial],
                      fontsize=9.5, color=INK2)
        ax.set_ylim(0.4, 1.0)
    axes[0].set_ylabel("Accuracy", fontsize=9.5, color=INK2)
    axes[0].annotate("chance", (1.0, 0.5), xycoords=("axes fraction", "data"), xytext=(-3, 3),
                     textcoords="offset points", ha="right", fontsize=8, color=INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.995, 1.06), ncol=2, frameon=False,
               fontsize=9, labelcolor=INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK, y=1.04)
    _save(fig, path)


def plot_measure_check(fake: pd.DataFrame, rho: dict, path,
                       title: str = "Measurement check on fake people: the dial we set against the value measured back"):
    fig, axes = plt.subplots(1, len(MEASURED), figsize=(3.4 * len(MEASURED), 3.5), facecolor=SURFACE)
    for ax, dial in zip(axes, MEASURED):
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        t, m = fake[f"true_{dial}"], fake[f"meas_{dial}"]
        ok = m.notna()
        lo, hi = min(t[ok].min(), m[ok].min()), max(t[ok].max(), m[ok].max())
        ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.scatter(t[ok], m[ok], s=28, color=BLUE, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        ax.set_title(f"rank correlation {rho[dial]:+.2f}", loc="left", fontsize=10.5, color=INK, pad=6)
        ax.set_xlabel(f"{LABELS[dial]}: set", fontsize=9, color=INK2)
        ax.set_ylabel("measured", fontsize=9, color=INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK, y=1.03)
    fig.tight_layout()
    _save(fig, path)
