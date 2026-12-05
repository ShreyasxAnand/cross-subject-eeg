"""Band-shuffle profile of the frozen Stage 1 EEGNets, on real or fake people .

Same method as `scripts/sim_band_ablation.py` (its `band_mask` and `split` are imported unchanged):
each trial is split into a frequency band and the rest with complementary FFT masks (1 Hz
raised-cosine edges); the band part is replaced by the band part of another trial of the same
person. Two kinds of permutation:
    across  any trial of the person (both classes): breaks the band's link to the label
    within  only trials of the same class: disturbs the signal the same way, keeps the label link
so  within - across  is the information the band carries, free of the "the network was disturbed"
confound. A shuffle can also be restricted to a channel group or a time segment (A2).

    python -m scripts.sim_band_profile real --preset a1 --name A1_real_bands
    python -m scripts.sim_band_profile real --preset a2 --bands 4-8,1-4 --name A2_real_where
    python -m scripts.sim_band_profile fake --preset a1 --name A3_fake_bands
    python -m scripts.sim_band_profile real --preset hp5 --ckpt results/eegnet_dev_hp5 --root results/hp5 --name 4a_real_bands

Real people: each of the 6 dev-fold networks scores its own 9 test people (session 2, that fold's
training scaler), exactly as in Stage 1. Fake people: the 100 realism-check people (seeds 0-99,
200 trials), scored by all 6 networks, both normalisation modes. Nothing is trained or tuned.
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from eegproj.channels import CHANNELS
from eegproj.data import PreprocConfig, load_subjects
from eegproj.fake_eval import load_frozen, normalise, predict_array
from eegproj.train import get_device
from scripts.sim_band_ablation import band_mask, split

N_PERM = 5
BANDS = {"lt1": (-10.0, 1.0), "1-4": (1.0, 4.0), "4-8": (4.0, 8.0), "8-13": (8.0, 13.0),
         "13-15": (13.0, 15.0), "15+": (15.0, 1000.0)}           # a partition of unity
JOINT = {"0-15": (-10.0, 15.0)}
# Stage 1 at 5 Hz: what the 5 Hz high-pass lets through below its edge, and 5-8 Hz.
HP5_BANDS = {"lt5": (-10.0, 5.0), "5-8": (5.0, 8.0)}
FRONTAL = ["Fz", "F3", "F4"]
GROUPS = {"frontal": FRONTAL, "centpar": [c for c in CHANNELS if c not in FRONTAL]}
SEGMENTS = {"early": (-10.0, 2.0), "late": (2.0, 10.0)}        # s after the cue; window is 0.5-3.5
RAMP = 0.2                                                       # s, crossfade at the 2.0 s boundary


def perm_for(y: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "across":
        return rng.permutation(len(y))
    p = np.arange(len(y))
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        p[idx] = rng.permutation(idx)
    return p


def time_weight(n_times: int, sfreq: float, tmin: float, seg: tuple[float, float]) -> np.ndarray:
    t = tmin + np.arange(n_times) / sfreq
    up = lambda x: np.clip(0.5 - 0.5 * np.cos(np.pi * np.clip((x + RAMP / 2) / RAMP, 0, 1)), 0, 1)
    return up(t - seg[0]) * up(seg[1] - t)


def shuffle(X: np.ndarray, y: np.ndarray, mask: np.ndarray, kind: str, rng, chans=None, w=None) -> np.ndarray:
    band, rest = split(X, mask)
    other = band[perm_for(y, kind, rng)]
    if chans is None and w is None:
        return rest + other
    mixed = band.copy()
    ch = slice(None) if chans is None else chans
    ww = 1.0 if w is None else w
    mixed[:, ch] = (1 - ww) * band[:, ch] + ww * other[:, ch]
    return rest + mixed


def conditions(preset: str, bands: list[str] | None = None) -> list[dict]:
    out = []
    if preset == "a1":
        for b in list(BANDS) + list(JOINT):
            for kind in ("across", "within"):
                out.append({"name": f"{b}|{kind}", "band": b, "kind": kind, "group": None, "seg": None})
    elif preset == "a2":
        for b in bands:
            for kind in ("across", "within"):
                for g in GROUPS:
                    out.append({"name": f"{b}|{kind}|{g}", "band": b, "kind": kind, "group": g, "seg": None})
                for s in SEGMENTS:
                    out.append({"name": f"{b}|{kind}|{s}", "band": b, "kind": kind, "group": None, "seg": s})
    elif preset == "hp5":
        # Stage 1 at 5 Hz, gaze check 4a: each band over the full window and each half, across and within
        for b in bands or ["lt5", "5-8", "8-13", "13-15"]:
            for kind in ("across", "within"):
                out.append({"name": f"{b}|{kind}", "band": b, "kind": kind, "group": None, "seg": None})
                for sg in SEGMENTS:
                    out.append({"name": f"{b}|{kind}|{sg}", "band": b, "kind": kind, "group": None, "seg": sg})
    else:
        raise ValueError(preset)
    return out


class Shuffler:
    def __init__(self, conds: list[dict], n_times: int, sfreq: float, tmin: float):
        self.conds, self.masks, self.w, self.ch = conds, {}, {}, {}
        for b, (lo, hi) in {**BANDS, **JOINT, **HP5_BANDS}.items():
            self.masks[b] = band_mask(n_times, sfreq, lo, hi)
        total = sum(self.masks[b] for b in BANDS)
        assert np.allclose(total, 1.0), "single bands must be a partition of unity"
        for s, seg in SEGMENTS.items():
            self.w[s] = time_weight(n_times, sfreq, tmin, seg)
        assert np.allclose(self.w["early"] + self.w["late"], 1.0)
        for g, names in GROUPS.items():
            self.ch[g] = [CHANNELS.index(c) for c in names]

    def versions(self, X: np.ndarray, y: np.ndarray, person_key: int):
        """Yield (condition name, list of N_PERM shuffled copies of X)."""
        for c in self.conds:
            rng = np.random.default_rng([person_key, zlib.crc32(c["name"].encode())])
            chans = self.ch[c["group"]] if c["group"] else None
            w = self.w[c["seg"]] if c["seg"] else None
            yield c["name"], [shuffle(X, y, self.masks[c["band"]], c["kind"], rng, chans, w) for _ in range(N_PERM)]


def run_real(conds, frozen, pre, device) -> pd.DataFrame:
    n_times = int(round((pre.tmax - pre.tmin) * pre.sfreq))
    sh = Shuffler(conds, n_times, pre.sfreq, pre.tmin)
    rows = []
    for name, model, scaler, meta in frozen:
        data = load_subjects(meta["test"], pre)
        for s in meta["test"]:
            X, y = data[s]["2"]["X"].astype(np.float64), data[s]["2"]["y"]
            acc = lambda Z: float((predict_array(model, scaler.transform(Z.astype(np.float32)), device) == y).mean())
            rows.append({"person": s, "network": name, "mode": "real", "cond": "none", "acc": acc(X)})
            for cname, Zs in sh.versions(X, y, s):
                rows.append({"person": s, "network": name, "mode": "real", "cond": cname,
                             "acc": float(np.mean([acc(Z) for Z in Zs]))})
            print(f"{name} s{s:02d} none {rows[-len(conds) - 1]['acc']:.3f}", flush=True)
    return pd.DataFrame(rows)


def fake_people(n: int, pre, make_person=None):
    """The realism-check fake people: person i uses default_rng(i) for its dials and its signals."""
    from eegproj.sim import build_head_model, sample_dials, simulate_person
    head = build_head_model()
    for i in range(n):
        if make_person is not None:
            yield i, make_person(i, head, pre)
            continue
        rng = np.random.default_rng(i)
        dials = sample_dials(rng)
        yield i, simulate_person(dials, head, n_trials=200, rest_seconds=0.0, seed=rng, cfg=pre)


def score_all(Z: np.ndarray, y: np.ndarray, frozen, device) -> dict:
    out = {}
    for name, model, scaler, _ in frozen:
        for how in ("real", "self"):
            out[(name, how)] = float((predict_array(model, normalise(Z.astype(np.float32), scaler, how), device) == y).mean())
    return out


def run_fake(conds, frozen, pre, device, n_people: int = 100, people=None) -> pd.DataFrame:
    """people: optional iterable of (i, person dict, nets) where nets restricts which frozen networks
    score that person (used for fold-fitted simulator variants); default: realism people, all nets."""
    n_times = int(round((pre.tmax - pre.tmin) * pre.sfreq))
    sh = Shuffler(conds, n_times, pre.sfreq, pre.tmin)
    rows = []
    t0 = time.time()
    source = people if people is not None else ((i, p, frozen) for i, p in fake_people(n_people, pre))
    for i, person, nets in source:
        X, y = person["X"].astype(np.float64), person["y"]
        for (net, how), a in score_all(X, y, nets, device).items():
            rows.append({"person": i, "network": net, "mode": how, "cond": "none", "acc": a})
        for cname, Zs in sh.versions(X, y, 100_000 + i):
            accs = [score_all(Z, y, nets, device) for Z in Zs]
            for key in accs[0]:
                rows.append({"person": i, "network": key[0], "mode": key[1], "cond": cname,
                             "acc": float(np.mean([a[key] for a in accs]))})
        if i % 10 == 0:
            print(f"fake person {i} done ({time.time() - t0:.0f} s)", flush=True)
    return pd.DataFrame(rows)


def _wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    try:
        return float(stats.wilcoxon(a, b).pvalue)
    except ValueError:
        return float("nan")


def summarise(df: pd.DataFrame, mode: str = "real") -> dict:
    """Per condition, on per-person accuracy (mean over the networks that scored the person)."""
    wide = df[df["mode"] == mode].groupby(["person", "cond"])["acc"].mean().unstack("cond")
    base = wide["none"]
    above = base.mean() - 0.5
    out = {"n_people": int(len(wide)), "none_mean": float(base.mean()), "above_chance": float(above), "conds": {}}
    for c in wide.columns:
        if c == "none":
            continue
        d = base - wide[c]
        out["conds"][c] = {"mean": float(wide[c].mean()), "drop": float(d.mean()), "p": _wilcoxon(base, wide[c]),
                           "share": float(d.mean() / above) if above > 0 else float("nan"),
                           "worse": int((d > 0).sum()), "better": int((d < 0).sum())}
    # information drop: within - across for the same band / group / segment
    out["info"] = {}
    for c in wide.columns:
        if "|across" in c:
            w = c.replace("|across", "|within")
            if w in wide.columns:
                d = wide[w] - wide[c]
                key = c.replace("|across", "")
                out["info"][key] = {"info_drop": float(d.mean()), "p": _wilcoxon(wide[w], wide[c]),
                                    "share": float(d.mean() / above) if above > 0 else float("nan")}
    return out


def to_markdown(summ: dict, title: str) -> str:
    lines = [f"### {title}", "",
             f"{summ['n_people']} people, unshuffled mean {100 * summ['none_mean']:.1f}% "
             f"({100 * summ['above_chance']:.1f} points above chance)", "",
             "| condition | mean % | drop (pts) | Wilcoxon p | share of above-chance | worse / better |",
             "|---|---|---|---|---|---|"]
    for c, s in summ["conds"].items():
        lines.append(f"| {c} | {100 * s['mean']:.1f} | {100 * s['drop']:+.1f} | {s['p']:.2g} | {s['share']:+.2f} | "
                     f"{s['worse']} / {s['better']} |")
    lines += ["", "| band / place (info drop = within - across) | info drop (pts) | Wilcoxon p | share |", "|---|---|---|---|"]
    for k, s in summ["info"].items():
        lines.append(f"| {k} | {100 * s['info_drop']:+.1f} | {s['p']:.2g} | {s['share']:+.2f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("who", choices=["real", "fake"])
    ap.add_argument("--preset", default="a1", choices=["a1", "a2", "hp5"])
    ap.add_argument("--bands", help="for a2 / hp5: comma-separated band names")
    ap.add_argument("--people", type=int, default=100)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", default="results/eegnet_dev", help="baseline run with the frozen networks")
    ap.add_argument("--root", default="results/overnight", help="output folder (results go to <root>/<name>)")
    args = ap.parse_args()
    out = Path(args.root) / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    device = get_device()
    frozen = load_frozen(args.ckpt, device)
    pre = PreprocConfig(**frozen[0][3]["preproc"])
    conds = conditions(args.preset, args.bands.split(",") if args.bands else None)
    df = run_real(conds, frozen, pre, device) if args.who == "real" else run_fake(conds, frozen, pre, device, args.people)
    df.to_csv(out / "per_condition.csv", index=False)

    summ = {how: summarise(df, how) for how in (("real",) if args.who == "real" else ("real", "self"))}
    if args.who == "real":
        stage1 = pd.read_csv(Path(args.ckpt) / "per_subject.csv").set_index("subject")["acc"]
        none = df[df.cond == "none"].set_index("person")["acc"]
        summ["reproduces_stage1"] = bool(np.allclose(none.sort_index(), stage1.loc[none.sort_index().index]))
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    md = "".join(to_markdown(summ[how], f"{args.who} people, normalisation '{how}'") + "\n" for how in summ if how in ("real", "self"))
    (out / "summary.md").write_text(md)
    print(md)
    if "reproduces_stage1" in summ:
        print("Unshuffled reproduces Stage 1 person by person:", summ["reproduces_stage1"])


if __name__ == "__main__":
    main()
