"""Build the loader's cache for all 54 people with a non-default preprocessing .

Calls the unchanged loader (`eegproj.data.load_subject`) person by person. Cache file names carry the
config, so this only adds files; people already cached are skipped by the loader itself. Prints one
line per person with the elapsed time, so a background run can be followed in its log.

    python -m scripts.data_build_cache --l-freq 5.0                          # network window, 0.5-3.5 s
    python -m scripts.data_build_cache --l-freq 5.0 --tmin -1.5 --tmax 3.5   # with a pre-cue baseline
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace

from eegproj.data import PreprocConfig, load_subject
from eegproj.folds import ALL_SUBJECTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l-freq", type=float, required=True)
    ap.add_argument("--tmin", type=float)
    ap.add_argument("--tmax", type=float)
    args = ap.parse_args()
    cfg = replace(PreprocConfig(), l_freq=args.l_freq,
                  **({} if args.tmin is None else {"tmin": args.tmin}),
                  **({} if args.tmax is None else {"tmax": args.tmax}))
    print(f"config: {cfg}\ntag: {cfg.tag()}", flush=True)
    t0 = time.time()
    for s in ALL_SUBJECTS:
        d = load_subject(s, cfg)
        print(f"s{s:02d}: " + ", ".join(f"session {k} X {v['X'].shape} y {v['y'].shape} rest {v['rest'].shape}"
                                        for k, v in d.items()) + f"  ({time.time() - t0:.0f} s)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
