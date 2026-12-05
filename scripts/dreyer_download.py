"""Download Dreyer2023 (MOABB 1.7.2, OSF per-subject zips) one subject at a time. Download only: nothing is loaded
or preprocessed. Stops if free disk falls below 12 GB (keeps 10 GB to spare).

    python -m scripts.dreyer_download          # log: results/dreyer2023/download.log
"""
import shutil
import sys
import time

from moabb.datasets import Dreyer2023

MIN_FREE_GB = 12.0


def main():
    d = Dreyer2023()
    t0 = time.time()
    for s in d.subject_list:
        free = shutil.disk_usage("/").free / 1e9
        if free < MIN_FREE_GB:
            print(f"STOP before subject {s}: {free:.1f} GB free < {MIN_FREE_GB}", flush=True)
            sys.exit(1)
        for attempt in range(3):
            try:
                d.download_by_subject(s)
                break
            except Exception as e:                     # network hiccup: retry twice
                print(f"subject {s} attempt {attempt + 1} failed: {e!r}", flush=True)
                time.sleep(10)
        else:
            print(f"subject {s} FAILED", flush=True)
            continue
        print(f"subject {s} ok ({time.time() - t0:.0f} s, {shutil.disk_usage('/').free / 1e9:.1f} GB free)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
