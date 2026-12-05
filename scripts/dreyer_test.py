"""Held-out test on Dreyer2023.
Pre-registered before any Dreyer signal was loaded. No training.

    python -m scripts.dreyer_test preprocess     # one subject at a time -> cache/dreyer/, results/dreyer2023/preprocess.csv
    python -m scripts.dreyer_test score          # every dev-fold network of each method -> results/dreyer2023/scores.csv
    python -m scripts.dreyer_test analyse        # primary comparison + descriptive -> results/dreyer2023/analysis/

Preprocessing matches eegproj/data.py (OpenBMI): per run, the 26 CHANNELS in CHANNELS order (case-insensitive
names), MNE's default FIR band-pass 5-45 Hz on the continuous run, resample to 250 Hz, trials 0.5-3.5 s after the
cue (event 769 left -> 0, 770 right -> 1), microvolts. Runs R1-R6 in order make one session; trials in recording order.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path("cache/dreyer")
OUT = Path("results/dreyer2023")
CUES = {"769": 0, "770": 1}                     # OpenViBE / GDF codes: left hand, right hand
N_REF = 20
FOLDS = [f"dev{k}" for k in range(6)]
SEEDS = (0, 1, 2)
METHODS = {"A": Path("results/jobs/adapt/real"), "R2": Path("results/jobs/adapt_v2/ea_first20"),
           "Brun": Path("results/jobs/adapt/ea"), "V2": Path("results/jobs/adapt_v2/adapt2")}
OPTIONAL = {"P": Path("results/jobs/erase/erase_p"), "T": Path("results/jobs/dial_adapt/dial")}
DEV_ACC = {"A": 71.57, "R2": 74.54, "Brun": 76.80, "V2": 74.87}     # dev folds, trials 21-200 (reports)


def epochs_from_raw(raw, cfg) -> tuple[np.ndarray, np.ndarray]:
    """One Dreyer run (mne Raw with BIDS annotations) -> X (n, 26, 750) µV float32, y (n,), as OpenBMI's
    `_epochs_from_run`: pick, filter, resample, cut at cue + tmin."""
    from eegproj.data import _filter_resample, _pick_channels
    ann = raw.annotations
    keep = [i for i, d in enumerate(ann.description) if d in CUES]
    if not keep:
        return np.empty((0, 26, 0), np.float32), np.empty(0, np.int64)
    sf0 = raw.info["sfreq"]
    samples = np.round((ann.onset[keep] - raw.first_time) * sf0).astype(int)       # at the original rate
    labels = np.array([CUES[ann.description[i]] for i in keep], np.int64)
    order = np.argsort(samples, kind="stable")
    samples, labels = samples[order], labels[order]
    eeg = _filter_resample(_pick_channels(raw), cfg)
    onsets = np.round(samples * (cfg.sfreq / sf0)).astype(int)
    start, n_times = int(round(cfg.tmin * cfg.sfreq)), int(round((cfg.tmax - cfg.tmin) * cfg.sfreq))
    data = eeg.get_data(units="uV")
    X, y = [], []
    for o, lab in zip(onsets, labels):
        a = o + start
        if a >= 0 and a + n_times <= data.shape[1]:
            X.append(data[:, a:a + n_times]); y.append(lab)
    return np.stack(X).astype(np.float32), np.array(y, np.int64)


def preprocess(max_subjects: int | None = None):
    import mne
    from mne_bids import read_raw_bids
    from moabb.datasets import Dreyer2023

    from eegproj.data import PreprocConfig
    cfg = PreprocConfig(l_freq=5.0)
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ds = Dreyer2023()
    subjects = ds.subject_list if max_subjects is None else ds.subject_list[:max_subjects]
    rows, t0 = [], time.time()
    for s in subjects:
        out = CACHE / f"dreyer_s{s:02d}_{cfg.tag()}.npz"
        t1 = time.time()
        try:
            if not out.exists():
                Xs, ys, runs = [], [], []
                paths = sorted(ds.data_path(s), key=lambda p: p.task)                 # R1acquisition ... R6online
                for k, bp in enumerate(paths):
                    raw = read_raw_bids(bp, verbose="ERROR")
                    X, y = epochs_from_raw(raw, cfg)
                    Xs.append(X); ys.append(y); runs.append(np.full(len(y), k))
                    del raw
                np.savez(out, X=np.concatenate(Xs), y=np.concatenate(ys), run=np.concatenate(runs),
                         tasks=np.array([p.task for p in paths]), sfreq_orig=512.0)
            z = np.load(out)
            X, y, run = z["X"], z["y"], z["run"]
            rows.append({"subject": s, "ok": True, "n_trials": len(y), "n_runs": len(np.unique(run)),
                         "n_left": int((y == 0).sum()), "n_right": int((y == 1).sum()),
                         "median_channel_sd_uv": float(np.median(X.std(axis=(0, 2)))),
                         "first20_left": int((y[:N_REF] == 0).sum()), "seconds": time.time() - t1})
        except Exception as e:                                   # logged, never silently dropped
            rows.append({"subject": s, "ok": False, "error": repr(e)[:300], "seconds": time.time() - t1})
        print(rows[-1], f"({time.time() - t0:.0f} s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "preprocess.csv", index=False)
    mne.set_log_level("WARNING")


# scoring (no training)

def predict_method(lab, model, scaler, meta, X, device) -> np.ndarray:
    """Predictions for trials 21.. of one Dreyer person (X all trials in recording order)."""
    import torch

    from eegproj.align import align, reference_matrix
    from eegproj.ref_features import band_cross_spectra, log_power
    from eegproj.train import forward
    from scripts.eval_checks import align_each, running_matrices
    ref, use = X[:N_REF], X[N_REF:]
    batch = {}
    if lab in ("A", "T"):
        Xs = use
    elif lab == "Brun":
        Xs = align_each(use, running_matrices(X))               # trial k whitened from trials 1..k-1
    else:                                                        # R2, V2, P: first-20 reference
        W = reference_matrix(ref)
        Xs = align(use, W)
        if lab == "V2":
            r = scaler.transform(align(ref, W))
            f = (log_power(band_cross_spectra(r, meta["model_kw"]["sfreq"])) - np.asarray(meta["ref_mean"],
                 np.float32)) / np.asarray(meta["ref_std"], np.float32)
            batch["feats"] = torch.from_numpy(f.astype(np.float32)).to(device)[None].expand(len(Xs), -1, -1)
    if lab == "T":
        raise SystemExit("arm T needs Dreyer rest dials; only scored if it beat A (it did not)")
    batch["x"] = torch.from_numpy(scaler.transform(Xs)).to(device)
    batch["subject"] = torch.zeros(len(Xs), dtype=torch.long, device=device)
    with torch.no_grad():
        model.eval()
        return forward(model, batch).argmax(1).cpu().numpy()


def score(methods: list[str]):
    from eegproj.checkpoint import load_checkpoint
    from eegproj.train import get_device
    device = get_device()
    prep = pd.read_csv(OUT / "preprocess.csv")
    subjects = prep[prep.ok].subject.astype(int).tolist()
    from eegproj.data import PreprocConfig
    tag = PreprocConfig(l_freq=5.0).tag()
    data = {s: np.load(CACHE / f"dreyer_s{s:02d}_{tag}.npz") for s in subjects}
    roots = {**METHODS, **OPTIONAL}
    rows = []
    for lab in methods:
        for f in FOLDS:
            for seed in SEEDS:
                model, scaler, meta = load_checkpoint(roots[lab] / f"{f}_seed{seed}" / "ckpt.pt", device)
                assert meta["preproc"]["l_freq"] == 5.0 and meta["preproc"]["tmin"] == 0.5
                for s in subjects:
                    X, y = data[s]["X"], data[s]["y"]
                    p = predict_method(lab, model, scaler, meta, X, device)
                    rows.append({"method": lab, "fold": f, "seed": seed, "subject": s,
                                 "acc": float((p == y[N_REF:]).mean()), "n_trials": int(len(p))})
        print(lab, "scored", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False)


def rule(d: np.ndarray, n_boot: int = 10_000) -> dict:
    rng = np.random.default_rng(0)
    d = np.round(d, 9)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    m = float(d.mean())
    verdict = ("better" if (m >= 1.0 and lo > 0) else "worse" if (m <= -1.0 and hi < 0)
               else "no detectable difference")
    return {"mean_diff_pts": m, "ci_lo": float(lo), "ci_hi": float(hi), "verdict": verdict, "n_people": len(d),
            "people_higher": int((d > 0).sum()), "people_lower": int((d < 0).sum()), "people_equal": int((d == 0).sum())}


def analyse():
    out = OUT / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    sc = pd.read_csv(OUT / "scores.csv")
    t = sc.groupby(["subject", "method"]).acc.mean().unstack("method") * 100      # mean over the 18 networks
    t.to_csv(out / "per_person.csv")
    methods = list(t.columns)
    table = pd.DataFrame({m: {"dreyer_mean": t[m].mean(), "dreyer_median": t[m].median(), "dreyer_sd": t[m].std(),
                              "below_70": int((t[m] < 70).sum()), "dev_mean": DEV_ACC.get(m, np.nan),
                              "gap_dev_minus_dreyer": DEV_ACC.get(m, np.nan) - t[m].mean()} for m in methods}).T
    table.to_csv(out / "methods.csv")
    comps = [{"comparison": "Brun vs A", "kind": "primary", **rule((t.Brun - t.A).values)}]
    for a, b in [("R2", "A"), ("V2", "A"), ("Brun", "R2"), ("V2", "R2")] + [(m, "R2") for m in ("P",) if m in t]:
        comps.append({"comparison": f"{a} vs {b}", "kind": "descriptive", **rule((t[a] - t[b]).values)})
    net = sc.pivot_table(index=["fold", "seed", "subject"], columns="method", values="acc")
    per_net = ((net.Brun - net.A) * 100).groupby(["fold", "seed"]).mean()
    comps[0]["networks_favouring"] = int((per_net > 0).sum())
    comps[0]["per_network_range"] = [float(per_net.min()), float(per_net.max())]
    cp = pd.DataFrame(comps)
    cp.to_csv(out / "comparisons.csv", index=False)
    (out / "report.json").write_text(json.dumps({"methods": table.to_dict("index"), "comparisons": comps}, indent=1))
    pd.set_option("display.width", 220)
    print(table.round(2).to_string())
    print()
    print(cp.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preprocess", "score", "analyse"])
    ap.add_argument("--max-subjects", type=int)
    ap.add_argument("--methods", default="A,R2,Brun,V2")
    a = ap.parse_args()
    if a.cmd == "preprocess":
        preprocess(a.max_subjects)
    elif a.cmd == "score":
        score(a.methods.split(","))
    else:
        analyse()


if __name__ == "__main__":
    main()
