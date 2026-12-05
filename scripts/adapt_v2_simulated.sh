#!/usr/bin/env bash
# Adapt v2 answer key: gain-spread sweep at depth 0.5 and 0.2 in parallel, then the report.
set -u
cd "$(dirname "$0")/.."
source ~/miniforge3/etc/profile.d/conda.sh && conda activate eeg
mkdir -p results/adapt_v2/answer_key/logs
pids=()
for depth in 0.5 0.2; do
  python -m scripts.adapt_v2_simulated sweep --depth $depth --l-freq 5.0 > results/adapt_v2/answer_key/logs/gain_sd_depth${depth}.log 2>&1 &
  pids+=($!); sleep 3
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
[ $fail = 0 ] && python -m scripts.adapt_v2_simulated report > results/adapt_v2/answer_key/logs/report.log 2>&1
echo "ANSWER_KEY_EXIT $fail $(date -u +%T)" >> results/adapt_v2/answer_key/logs/done.txt
