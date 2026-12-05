"""Sample GPU and system load while something runs, then summarise.

    python -m scripts.bench_monitor sample OUT.csv        # every 0.5 s until killed (SIGTERM / Ctrl-C)
    python -m scripts.bench_monitor summary OUT.csv [--skip SECONDS]

Columns: time, GPU utilisation %, GPU memory used MiB, system CPU busy % (all cores = 100),
1-minute load average, system memory used GiB (total minus available).
"""
from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time

import pandas as pd
import psutil


def sample(path: str, every: float = 0.5):
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    psutil.cpu_percent(None)
    with open(path, "w") as f:
        f.write("t,gpu_util,gpu_mem_mib,cpu_pct,load1,mem_used_gib\n")
        t0 = time.time()
        while not stop["now"]:
            try:
                q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                util, mem = (float(v) for v in q.strip().split("\n")[0].split(","))
            except Exception:
                util = mem = float("nan")
            vm = psutil.virtual_memory()
            f.write(f"{time.time() - t0:.2f},{util},{mem},{psutil.cpu_percent(None)},{psutil.getloadavg()[0]},"
                    f"{(vm.total - vm.available) / 2**30:.3f}\n")
            f.flush()
            try:
                time.sleep(every)
            except KeyboardInterrupt:
                break


def summary(path: str, skip: float = 0.0) -> dict:
    d = pd.read_csv(path)
    d = d[d.t >= skip]
    return {"seconds": float(d.t.max() - d.t.min()) if len(d) else 0.0,
            "gpu_util_mean": float(d.gpu_util.mean()), "gpu_util_median": float(d.gpu_util.median()),
            "gpu_mem_max_mib": float(d.gpu_mem_mib.max()), "cpu_pct_mean": float(d.cpu_pct.mean()),
            "load1_max": float(d.load1.max()), "mem_used_max_gib": float(d.mem_used_gib.max())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "summary"])
    ap.add_argument("path")
    ap.add_argument("--skip", type=float, default=0.0)
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.path)
    else:
        print(summary(a.path, a.skip))
        sys.exit(0)
