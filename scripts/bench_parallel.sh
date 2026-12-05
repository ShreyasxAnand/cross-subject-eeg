#!/usr/bin/env bash
# Step 0 benchmark : N identical dev0 seed-0 baseline runs at once
# (run_jobs.py `one`, arm real, 5 Hz), starts 5 s apart, GPU/CPU/memory sampled every 0.5 s.
#   bash scripts/bench_parallel.sh <tag> <N>      -> results/adapt/step0/<tag>/
set -u
TAG=$1; N=$2
OUT=results/adapt/step0/$TAG
mkdir -p "$OUT"
source ~/miniforge3/etc/profile.d/conda.sh && conda activate eeg
python -m scripts.bench_monitor sample "$OUT/monitor.csv" &
MON=$!
T0=$(date +%s.%N)
PIDS=()
for i in $(seq 1 "$N"); do
  /usr/bin/time -v python -m scripts.run_jobs one --arm real --fold dev0 --seed 0 --l-freq 5.0 \
      --out "$OUT/run$i" > "$OUT/run$i.log" 2>&1 &
  PIDS+=($!)
  [ "$i" -lt "$N" ] && sleep 5
done
for p in "${PIDS[@]}"; do wait "$p"; done
T1=$(date +%s.%N)
kill $MON; wait $MON 2>/dev/null
python - "$OUT" "$N" "$T0" "$T1" <<'EOF'
import json, sys, re
from pathlib import Path
from scripts.bench_monitor import summary
out, n, t0, t1 = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
runs = []
for i in range(1, n + 1):
    r = json.loads((out / f"run{i}" / "result.json").read_text())
    log = (out / f"run{i}.log").read_text()
    rss = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", log).group(1)) / 2**20
    runs.append({"test_acc": r["test_acc"], "best_epoch": r["best"]["epoch"], "epochs": r["epochs_run"],
                 "fit_s": r["fit_s"], "wall_s": r["wall_s"], "s_per_epoch": r["fit_s"] / r["epochs_run"],
                 "rss_gib": rss})
batch = t1 - t0
res = {"tag": out.name, "n": n, "batch_wall_s": batch, "runs_per_hour": 3600 * n / batch,
       "runs": runs, "monitor": summary(str(out / "monitor.csv"), skip=5 * (n - 1) + 10),
       "mem_used_max_gib_whole_batch": summary(str(out / "monitor.csv"))["mem_used_max_gib"]}
(out / "summary.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
EOF
