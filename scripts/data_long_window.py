"""Cache OpenBMI trials with a pre-cue baseline: -1.5 to 3.5 s around the cue (diagnostic only).

Uses the unchanged loader (`eegproj.data.load_subjects`) with a different window, so it writes new
cache files next to the existing ones and changes nothing else. The 0.5-3.5 s part of these trials
is the same filtered signal the frozen networks see (filtering is done on the continuous run before
cutting). Used to measure real drop depth on both sides against a pre-cue baseline, and drop onset
without the 0.87 s floor .

    python -m scripts.data_long_window
"""
from __future__ import annotations

import time

from eegproj.data import PreprocConfig, load_subject
from eegproj.folds import ALL_SUBJECTS

LONG = PreprocConfig(tmin=-1.5, tmax=3.5)


def main():
    t0 = time.time()
    for s in ALL_SUBJECTS:
        d = load_subject(s, LONG)
        print(f"s{s:02d}: " + ", ".join(f"session {k} {v['X'].shape}" for k, v in d.items())
              + f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
