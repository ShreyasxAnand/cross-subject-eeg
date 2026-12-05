#!/usr/bin/env bash
# Answer key : four sweeps in parallel (rhythm speed, gain spread x depth 0.5, 0.2), then the report.
# Run after the batch: needs all 18 A (real) and 18 D (adapt) networks in results/jobs/adapt/.
set -u
cd "$(dirname "$0")/.."
source ~/miniforge3/etc/profile.d/conda.sh && conda activate eeg
mkdir -p results/adapt/answer_key/logs
pids=()
for depth in 0.5 0.2; do for dial in mu_freq gain_sd; do
  python -m scripts.adapt_v1_simulated sweep --dial $dial --depth $depth --l-freq 5.0 \
      > results/adapt/answer_key/logs/${dial}_depth${depth}.log 2>&1 &
  pids+=($!); sleep 3
done; done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
[ $fail = 0 ] && python -m scripts.adapt_v1_simulated report > results/adapt/answer_key/logs/report.log 2>&1
echo "ANSWER_KEY_EXIT $fail $(date -u +%T)" >> results/adapt/answer_key/logs/done.txt
