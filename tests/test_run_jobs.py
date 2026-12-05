"""Job runner: jobs with a result.json are skipped, so an interrupted batch resumes; nothing else is."""
import sys
from pathlib import Path

import pytest

from scripts.run_jobs import Job, is_done, job_dir, parse_jobs, pending, run

# Stand-in for training: records that it ran, then writes result.json unless the seed is 99 (a failing job).
FAKE_JOB = """
import pathlib, sys
out, calls, seed = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
with open(calls, "a") as f:
    f.write(out.as_posix() + "\\n")
print("training", out)
if seed == 99:
    sys.exit(1)
out.mkdir(parents=True, exist_ok=True)
(out / "result.json").write_text("{}")
"""


def _cmd(calls: Path):
    return lambda job, run_dir, l_freq: [sys.executable, "-c", FAKE_JOB, str(job_dir(run_dir, job)), str(calls),
                                         str(job.seed)]


def _ran(calls: Path) -> list[str]:
    return sorted(Path(p).name for p in calls.read_text().split()) if calls.exists() else []


def test_parse_jobs_expands_ranges():
    jobs = parse_jobs("real,orig", "dev0-dev2,dev5", "0-1")
    assert len(jobs) == 2 * 4 * 2
    assert Job("orig", "dev5", 1) in jobs and Job("real", "dev1", 0) in jobs
    with pytest.raises(ValueError):
        parse_jobs("nope", "dev0", "0")


def test_pending_skips_only_jobs_with_a_result(tmp_path):
    a, b, c = Job("real", "dev0", 0), Job("real", "dev0", 1), Job("orig", "dev0", 0)
    (job_dir(tmp_path, a)).mkdir(parents=True)
    (job_dir(tmp_path, a) / "result.json").write_text("{}")
    (job_dir(tmp_path, b)).mkdir(parents=True)
    (job_dir(tmp_path, b) / "ckpt.pt").write_text("half-written")       # interrupted: no result.json
    assert is_done(tmp_path, a) and not is_done(tmp_path, b)
    assert pending(tmp_path, [a, b, c, b]) == [b, c]                     # done skipped, duplicate dropped, order kept


def test_run_skips_finished_jobs_and_resumes_after_interruption(tmp_path):
    calls = tmp_path / "calls.txt"
    jobs = [Job("real", f"dev{f}", s) for f in range(3) for s in range(2)]
    run_dir = tmp_path / "batch"
    # Pretend a previous batch finished two jobs and was interrupted in a third.
    for j in jobs[:2]:
        job_dir(run_dir, j).mkdir(parents=True)
        (job_dir(run_dir, j) / "result.json").write_text("{}")
    job_dir(run_dir, jobs[2]).mkdir(parents=True)

    res = run(jobs, run_dir, n_parallel=3, l_freq=5.0, cmd_for=_cmd(calls), poll=0.05)
    assert sorted(res["skipped"]) == sorted(j.tag for j in jobs[:2])
    assert sorted(res["done"]) == sorted(j.tag for j in jobs[2:]) and res["failed"] == []
    assert _ran(calls) == sorted(job_dir(run_dir, j).name for j in jobs[2:])
    assert all((run_dir / "logs" / f"{j.tag}.log").read_text().count("training") == 1 for j in jobs[2:])
    assert not (run_dir / "logs" / f"{jobs[0].tag}.log").exists()

    calls.unlink()
    res = run(jobs, run_dir, n_parallel=3, l_freq=5.0, cmd_for=_cmd(calls), poll=0.05)
    assert res["done"] == [] and len(res["skipped"]) == len(jobs) and _ran(calls) == []


def test_failed_job_is_reported_and_rerun_next_time(tmp_path):
    calls = tmp_path / "calls.txt"
    jobs = [Job("real", "dev0", 0), Job("real", "dev0", 99)]
    res = run(jobs, tmp_path, n_parallel=2, l_freq=5.0, cmd_for=_cmd(calls), poll=0.05)
    assert res["done"] == [jobs[0].tag] and res["failed"] == [jobs[1].tag]
    assert pending(tmp_path, jobs) == [jobs[1]]
    assert "will rerun next time" in (tmp_path / "logs" / f"{jobs[1].tag}.log").read_text()
    calls.unlink()
    run(jobs, tmp_path, n_parallel=2, l_freq=5.0, cmd_for=_cmd(calls), poll=0.05)
    assert _ran(calls) == ["dev0_seed99"]
