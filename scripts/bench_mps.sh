#!/usr/bin/env bash
# Step 0 : after the non-MPS benchmark, start NVIDIA MPS and repeat 2 and 3 runs at once.
# The MPS daemon is left running (the batch may use it); stop with: echo quit | nvidia-cuda-mps-control
set -u
cd "$(dirname "$0")/.."
while [ ! -f results/adapt/step0/bench_nomps.done ]; do sleep 5; done
export CUDA_MPS_LOG_DIRECTORY=$PWD/results/adapt/step0/mps_log
nvidia-cuda-mps-control -d && echo "MPS started $(date -u +%T)" > results/adapt/step0/mps_started.txt
for n in 2 3; do bash scripts/bench_parallel.sh MPS${n} $n > results/adapt/step0/MPS${n}.out 2>&1; done
echo get_server_list | nvidia-cuda-mps-control >> results/adapt/step0/mps_started.txt
echo done > results/adapt/step0/bench_mps.done
