"""Golden test for simulator changes .

Every new simulator option sits behind a flag that is off by default. With every flag off the
simulator must give exactly what it gave before the overnight changes:

  1. hashes   the 100 realism-check fake people (seeds 0-99, `sample_dials` -> `simulate_person`,
              200 trials, no rest, real fsaverage head model) hash to the values stored in
              tests/data/sim_pre_overnight.json, made with the pre-change sim.py (md5 in the file);
  2. scores   (--scores) `python main.py realism` (main.py untouched) on the same 100 people and
              6 frozen networks reproduces results/realism_eegnet/realism.csv in every cell,
              both normalisation modes.

    python -m scripts.sim_golden_check --make          # once, before any change (refuses to overwrite)
    python -m scripts.sim_golden_check                 # hashes only (CPU, ~1 min)
    python -m scripts.sim_golden_check --scores TAG    # hashes + full realism rerun -> results/overnight/golden/TAG
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from eegproj.checkpoint import load_checkpoint
from eegproj.data import PreprocConfig
from eegproj.sim import build_head_model, sample_dials, simulate_person

REF = Path("tests/data/sim_pre_overnight.json")
REALISM_REF = Path("results/realism_eegnet/realism.csv")


def _h(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def person_hashes(n: int = 100) -> list[dict]:
    pre = PreprocConfig(**load_checkpoint("results/eegnet_dev/ckpt/dev0_rep0.pt", "cpu")[2]["preproc"])
    head = build_head_model()
    out = []
    for i in range(n):
        rng = np.random.default_rng(i)
        dials = sample_dials(rng)
        p = simulate_person(dials, head, n_trials=200, rest_seconds=0.0, seed=rng, cfg=pre)
        out.append({"person": i, "X": _h(p["X"]), "y": _h(p["y"]), "gain": _h(p["gain"])})
    return out


def check_scores(tag: str) -> bool:
    name = f"overnight/golden/{tag}"
    subprocess.run([sys.executable, "main.py", "realism", "--people", "100", "--trials", "200", "--seed", "0",
                    "--name", name], check=True)
    new = pd.read_csv(Path("results") / name / "realism.csv")
    ref = pd.read_csv(REALISM_REF)
    cols = [c for c in ref.columns if c in new.columns]
    missing = [c for c in ref.columns if c not in new.columns]
    same = not missing and new[cols].shape == ref[cols].shape and bool((new[cols].values == ref[cols].values).all())
    print(f"scores: {'IDENTICAL' if same else 'DIFFERENT'} to {REALISM_REF} "
          f"({len(cols)} columns x {len(ref)} people compared; missing columns: {missing})")
    return same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--scores", metavar="TAG")
    args = ap.parse_args()
    if args.make:
        if REF.exists():
            raise SystemExit(f"{REF} exists; refusing to overwrite the golden reference")
        md5 = hashlib.md5(Path("eegproj/sim.py").read_bytes()).hexdigest()
        REF.write_text(json.dumps({"sim_py_md5": md5, "people": person_hashes()}, indent=1))
        print(f"wrote {REF} (sim.py md5 {md5})")
        return
    ref = json.loads(REF.read_text())
    now = person_hashes(len(ref["people"]))
    bad = [r["person"] for r, n in zip(ref["people"], now) if r != n]
    print(f"hashes: {'IDENTICAL' if not bad else 'DIFFERENT for people ' + str(bad)} "
          f"({len(now)} people; reference made with sim.py md5 {ref['sim_py_md5']})")
    ok = not bad
    if args.scores:
        ok = check_scores(args.scores) and ok
    print("GOLDEN TEST:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
