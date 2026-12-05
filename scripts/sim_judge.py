"""Apply the pre-registered C rule.

C passes iff
  - every included flag's target still improves: distance <= 0.75 x baseline with the 95% interval of
    the change below 0 (D_common for B2u, D_ipsi for B4, D_profile for B5b; for B5a the network-side
    timing gap T from sim_compare_timing, same condition), and
  - no other distance of the nine guards rises by more than 10% of its baseline value with the
    interval of the rise above 0.

    python -m scripts.sim_judge C_combined --targets D_common,D_ipsi[,D_profile] [--timing]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path("results/overnight")
GUARDS = ["D_profile", "D_spec_plain", "D_spec_lap", "D_common", "D_amp", "D_curv", "D_ipsi", "D_sdratio", "D_curve"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--targets", required=True)
    ap.add_argument("--timing", action="store_true")
    args = ap.parse_args()
    res = json.loads((ROOT / args.name / "compare_vs_B0_baseline.json").read_text())
    d0, d1, ci = res["distances_base"], res["distances_variant"], res["diff_ci"]
    targets = args.targets.split(",")
    out = {"targets": {}, "guards_worse": [], "timing": None}
    for t in targets:
        out["targets"][t] = {"base": d0[t], "variant": d1[t], "ci": ci[t],
                             "improved": bool(d1[t] <= 0.75 * d0[t] and ci[t][1] < 0)}
    for g in GUARDS:
        if g not in targets and d1[g] - d0[g] > 0.10 * d0[g] and ci[g][0] > 0:
            out["guards_worse"].append(g)
    ok = all(v["improved"] for v in out["targets"].values()) and not out["guards_worse"]
    if args.timing:
        tm = json.loads((ROOT / args.name / "timing_compare.json").read_text())["all_real"]
        out["timing"] = tm
        ok = ok and tm["improved"]
    out["verdict"] = "PASS" if ok else "FAIL"
    (ROOT / args.name / "judge_c.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
