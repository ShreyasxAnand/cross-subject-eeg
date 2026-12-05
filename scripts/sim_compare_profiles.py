"""Side-by-side band-shuffle profiles, real vs fake people (A3 rule, pre-registered).

share(band) = (unshuffled - across-shuffled) / (unshuffled - 0.5), on per-person accuracy (mean over the
networks that scored the person), population level. 95% intervals: bootstrap over people (2000
resamples; real and fake resampled separately). Timing: early share of a band's information,
info(early) / (info(early) + info(late)), info = within - across.

    python -m scripts.sim_compare_profiles --real A1_real_bands,A2_real_where --fake A3_fake_bands,A3_fake_where \
        --out A3_compare
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/overnight")
BANDS = ["lt1", "1-4", "4-8", "8-13", "13-15", "15+", "0-15"]
N_BOOT = 2000


def wide(runs: list[str], mode: str, people: set | None = None) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(ROOT / r / "per_condition.csv") for r in runs])
    df = df[df["mode"] == mode]
    w = df.groupby(["person", "cond"])["acc"].mean().unstack("cond")
    return w if people is None else w.loc[sorted(people & set(w.index))]


def stats(w: pd.DataFrame) -> dict:
    """Share per band and early share of 8-13 / 13-15 information, from a person-level table."""
    m = w.mean()
    above = m["none"] - 0.5
    out = {f"share_{b}": (m["none"] - m[f"{b}|across"]) / above for b in BANDS if f"{b}|across" in m}
    for b in ("8-13", "13-15", "lt1"):
        keys = [f"{b}|{k}|{s}" for k in ("within", "across") for s in ("early", "late")]
        if all(k in m for k in keys):
            e = m[f"{b}|within|early"] - m[f"{b}|across|early"]
            l = m[f"{b}|within|late"] - m[f"{b}|across|late"]
            out[f"early_share_{b}"] = e / (e + l) if (e + l) > 0 else np.nan
            out[f"info_early_{b}"], out[f"info_late_{b}"] = e, l
    out["mean_acc"] = m["none"]
    return out


def boot(w: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    idx = np.arange(len(w))
    return pd.DataFrame([stats(w.iloc[rng.choice(idx, len(idx))]) for _ in range(N_BOOT)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--fake", required=True)
    ap.add_argument("--mode", default="real")
    ap.add_argument("--subset", help="'deep': fake people with erd_depth >= 0.6 (realism_eegnet dials)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    real = wide(args.real.split(","), "real")
    people = None
    if args.subset == "deep":
        dials = pd.read_csv("results/realism_eegnet/realism.csv")
        people = set(dials.loc[dials.erd_depth >= 0.6, "person"])
    fake = wide(args.fake.split(","), args.mode, people)
    sr, sf = stats(real), stats(fake)
    br, bf = boot(real, rng), boot(fake, rng)
    rows, res = [], {"n_real": len(real), "n_fake": len(fake), "mode": args.mode, "subset": args.subset, "metrics": {}}
    for k in sr:
        if k not in sf:
            continue
        d = bf[k].values - br[k].values
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        res["metrics"][k] = {"real": float(sr[k]), "fake": float(sf[k]), "diff_fake_minus_real": float(sf[k] - sr[k]),
                             "real_ci": [float(x) for x in np.nanpercentile(br[k], [2.5, 97.5])],
                             "fake_ci": [float(x) for x in np.nanpercentile(bf[k], [2.5, 97.5])],
                             "diff_ci": [float(lo), float(hi)]}
        verdict = ""
        if k.startswith("share_") and k != "share_0-15":
            if sr[k] - sf[k] >= 0.10 and hi < 0:
                verdict = "MISSING in fakes"
            elif sf[k] - sr[k] >= 0.10 and lo > 0:
                verdict = "OVER-represented in fakes"
        if k == "early_share_8-13" and sf[k] <= sr[k] - 0.10 and hi < 0:
            verdict = "fake drops TOO LATE"
        res["metrics"][k]["verdict"] = verdict
        rows.append(f"| {k} | {sr[k]:.3f} [{res['metrics'][k]['real_ci'][0]:.2f}, {res['metrics'][k]['real_ci'][1]:.2f}] | "
                    f"{sf[k]:.3f} [{res['metrics'][k]['fake_ci'][0]:.2f}, {res['metrics'][k]['fake_ci'][1]:.2f}] | "
                    f"{sf[k] - sr[k]:+.3f} [{lo:+.2f}, {hi:+.2f}] | {verdict} |")
    # H3: fakes carry information only in the mu band
    keys = ["share_8-13", "share_13-15"] + [f"share_{b}" for b in ("lt1", "1-4", "4-8", "15+")]
    h3 = (all(k in sf for k in keys) and sf["share_8-13"] >= 0.80
          and all(sf[f"share_{b}"] <= 0.05 for b in ("lt1", "1-4", "4-8", "15+"))
          and sf["share_13-15"] <= sr["share_13-15"] + 0.05)
    res["H3_fakes_mu_only"] = bool(h3)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / f"compare_{args.mode}{'_' + args.subset if args.subset else ''}.json").write_text(json.dumps(res, indent=2))
    md = [f"Real: {len(real)} people; fake: {len(fake)} people (normalisation '{args.mode}'"
          f"{', subset ' + args.subset if args.subset else ''}). 95% bootstrap intervals.", "",
          "| measure | real | fake | fake − real | verdict |", "|---|---|---|---|---|", *rows, "",
          f"H3 (fakes carry information only in the mu band): {'HOLDS' if h3 else 'FAILS'}"]
    (out / f"compare_{args.mode}{'_' + args.subset if args.subset else ''}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
