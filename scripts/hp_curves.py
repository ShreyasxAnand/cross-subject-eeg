"""Loss and accuracy curves of the hyperparameter search (scripts/hp_search.py curves).

One figure per metric: a grid with one row per arm and one column per configuration (small multiples, shared y axis
within a row). Each panel: the training trials read in evaluation mode (every 4th) and the validation people, the
mean over the runs (bold, up to the shortest run: early stopping ends runs at different epochs) and every run
(faint). A dot marks the mean line's best validation value.
-> results/hp/curves_<name>_loss.png, results/hp/curves_<name>_acc.png
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TRAIN, VAL = "#257de0", "#f47230"            # categorical slots 1 and 2 (dataviz reference palette)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ARM_NAMES = {"v3_off": "EEGNet + alignment (control)", "v3": "Adapt v3", "twin": "mirror-twin"}


def _runs(tag, arm, folds, seeds):
    from scripts.hp_search import job_dir
    out = []
    for f in folds:
        for s in seeds:
            p = job_dir(tag, arm, f, s) / "history.json"
            if p.exists():
                out.append(json.loads(p.read_text()))
    return out


def _panel(ax, runs, k_train, k_val, lower_is_better, scale=1.0):
    if not runs:
        ax.text(0.5, 0.5, "no runs", transform=ax.transAxes, ha="center", color=INK2, fontsize=8)
        return
    n = min(len(h) for h in runs)
    for key, col in ((k_train, TRAIN), (k_val, VAL)):
        if key not in runs[0][0]:
            continue
        for h in runs:
            ax.plot([scale * e[key] for e in h], color=col, lw=0.7, alpha=0.28)
        m = scale * np.mean([[e[key] for e in h[:n]] for h in runs], axis=0)
        ax.plot(m, color=col, lw=2.0)
        if key == k_val:
            i = int(m.argmin() if lower_is_better else m.argmax())
            ax.plot([i], [m[i]], "o", ms=6, color=col, mec="white", mew=1.5, zorder=5)
            ax.annotate(f"{m[i]:.3f}" if lower_is_better else f"{m[i]:.1f}", (i, m[i]), xytext=(6, 8 if lower_is_better else -12),
                        textcoords="offset points", fontsize=8, color=INK,
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85})


def draw(cfgs: list[dict], folds, seeds, name: str, out_dir: Path = Path("results/hp")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    out_dir.mkdir(parents=True, exist_ok=True)
    arms = [a for a in ARM_NAMES if any(a in c["arms"] for c in cfgs)]
    paths = []
    for metric, k_tr, k_va, low, scale, ylab in (("loss", "train_eval_loss", "val_loss", True, 1.0, "cross-entropy"),
                                                  ("acc", "train_eval_acc", "val_acc", False, 100.0, "accuracy (%)")):
        fig, axes = plt.subplots(len(arms), len(cfgs), figsize=(2.9 * len(cfgs) + 0.6, 2.5 * len(arms) + 0.9),
                                 sharex=False, sharey="row", squeeze=False)
        for i, arm in enumerate(arms):
            for j, c in enumerate(cfgs):
                ax = axes[i, j]
                runs = _runs(c["tag"], arm, folds, seeds) if arm in c["arms"] else []
                _panel(ax, runs, k_tr, k_va, low, scale)
                ax.grid(True, color=GRID, lw=0.6)
                ax.set_axisbelow(True)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
                for sp in ("left", "bottom"):
                    ax.spines[sp].set_color(GRID)
                ax.tick_params(colors=INK2, labelsize=8, length=0)
                if i == 0:
                    ax.set_title(c.get("label", c["tag"]), fontsize=10, color=INK, loc="left")
                if j == 0:
                    ax.set_ylabel(f"{ARM_NAMES[arm]}\n{ylab}", fontsize=9, color=INK)
                if i == len(arms) - 1:
                    ax.set_xlabel("epoch", fontsize=9, color=INK2)
        fig.legend(handles=[Line2D([], [], color=TRAIN, lw=2, label="training people (evaluation mode, every 4th trial)"),
                            Line2D([], [], color=VAL, lw=2, label="validation people (new people, session 2)")],
                   loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=2, frameon=False, fontsize=9, labelcolor=INK)
        fig.text(0.01, 0.008, f"Bold: mean over the search runs of the panel (folds {', '.join(folds)}), drawn up to the shortest "
                 f"run. Faint: each run. Dot and number: best validation value of the mean line.", ha="left", va="bottom",
                 fontsize=8, color=INK2)
        fig.tight_layout(rect=(0, 0.03, 1, 0.955))
        p = out_dir / f"curves_{name}_{metric}.png"
        fig.savefig(p, dpi=140, facecolor="white")
        plt.close(fig)
        paths.append(p)
        print(f"wrote {p}")
    return paths
