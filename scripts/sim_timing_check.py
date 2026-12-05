"""Early vs late share of the 8-13 Hz information on fake people made under a scorecard variant.

Same shuffles as A2/A3 (8-13 Hz band, early 0.5-2.0 s vs late 2.0-3.5 s, across and within class,
5 permutations), on the 100 realism fake people simulated exactly as `sim_scorecard fake <variant>`
does (per-fold values; fold k's network scores fold k's version).

    python -m scripts.sim_timing_check onset_fold --name B5_timing
    python -m scripts.sim_compare_profiles --real A1_real_bands,A2_real_where --fake B5_timing --out B5_timing
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from eegproj.data import PreprocConfig
from eegproj.fake_eval import load_frozen
from eegproj.sim import build_head_model, sample_dials, simulate_person
from eegproj.train import get_device
from scripts.sim_band_profile import conditions, run_fake, summarise, to_markdown
from scripts.sim_scorecard import variant_factory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="B0_baseline")
    ap.add_argument("--levels")
    args = ap.parse_args()
    out = Path("results/overnight") / args.name
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    frozen = load_frozen("results/eegnet_dev", device)
    pre = PreprocConfig(**frozen[0][3]["preproc"])
    head = build_head_model()
    extra = {"base": args.base, **({"levels": json.loads(args.levels)} if args.levels else {})}
    realism_for = variant_factory(args.variant, frozen, extra)

    def people():
        for i in range(100):
            groups = {}
            for net in frozen:
                key, real, *ov = realism_for(i, net[0])
                groups.setdefault(key, (real, ov[0] if ov else {}, []))[2].append(net)
            for real, over, nets in groups.values():
                rng = np.random.default_rng(i)
                dials = sample_dials(rng)
                if over:
                    dials = replace(dials, **over)
                yield i, simulate_person(dials, head, n_trials=200, rest_seconds=0.0, seed=rng, cfg=pre, realism=real), nets

    conds = [c for c in conditions("a2", ["8-13"]) if c["seg"]]
    df = run_fake(conds, frozen, pre, device, people=people())
    df.to_csv(out / "per_condition.csv", index=False)
    summ = {how: summarise(df, how) for how in ("real", "self")}
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    md = "".join(to_markdown(summ[h], f"fake people ({args.variant}), normalisation '{h}'") + "\n" for h in summ)
    (out / "summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
