#!/bin/bash
# Unattended Stage 1 run: download OpenBMI, build the cache, smoke test, dev-fold baselines.
# Run from anywhere, ideally inside tmux (about 2.5 h on one A10G): bash scripts/data_pipeline.sh
# Progress: results/pipeline.log. Already-downloaded and already-cached subjects are skipped.
cd "$(dirname "$0")/.."
source ~/miniforge3/etc/profile.d/conda.sh
conda activate eeg 2>/dev/null
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
mkdir -p results
LOG=results/pipeline.log
say() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }

download() {  # all 54 subjects, 6 connections, already-downloaded files are skipped
python - 2>/dev/null <<'PY' | grep --line-buffered -E "^(downloaded|FAILED|ALL)" | tee -a results/pipeline.log
import time, warnings
warnings.simplefilter("ignore")
from concurrent.futures import ThreadPoolExecutor
from moabb.datasets import Lee2019_MI
ds = Lee2019_MI(train_run=True, test_run=True, resting_state=True)
def dl(s):
    t = time.time()
    for attempt in range(3):
        try:
            ds.data_path(s)
            print(f"downloaded s{s:02d} in {time.time() - t:.0f}s", flush=True)
            return
        except Exception as e:
            err = e
    print(f"FAILED s{s:02d}: {err}", flush=True)
with ThreadPoolExecutor(6) as ex:
    list(ex.map(dl, range(1, 55)))
print("ALL DOWNLOADS ATTEMPTED", flush=True)
PY
}

cache() {  # serial: one subject peaks near 10 GB of RAM
python - "$1" "$2" 2>/dev/null <<'PY' | grep --line-buffered -E "^(cached|FAILED)" | tee -a results/pipeline.log
import sys, time, warnings
warnings.simplefilter("ignore")
from eegproj.data import load_subject
for s in range(int(sys.argv[1]), int(sys.argv[2]) + 1):
    t = time.time()
    try:
        d = load_subject(s)
        info = {k: (v["X"].shape[0], int(v["y"].sum()), v["rest"].shape[1]) for k, v in d.items()}
        print(f"cached s{s:02d} in {time.time() - t:.0f}s (trials, right-hand, rest samples) {info}", flush=True)
    except Exception as e:
        print(f"FAILED s{s:02d}: {type(e).__name__}: {e}", flush=True)
PY
}

run() {  # run <name> <args...>
    name=$1; shift
    say "START $name: python main.py baseline $*"
    python main.py baseline --name "$name" "$@" > "results/$name.log" 2>&1
    say "END $name (exit $?): $(tail -1 results/$name.log)"
}

say "PIPELINE START"
download
say "caching subjects 1-12"; cache 1 12
run smoke_eegnet --folds dev --only dev0 --subjects 1-12 --epochs 30
say "caching subjects 13-54"; cache 13 54
say "cache files: $(ls cache/openbmi_*.npz | wc -l) of 54"
run eegnet_dev --model eegnet --folds dev
run eegnet_dev_pool4 --model eegnet --folds dev --pool1 4
run shallow_dev --model shallow --folds dev
say "PIPELINE DONE"
