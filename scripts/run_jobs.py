"""Run a batch of training jobs (arm, fold, seed), N at a time, one process and one log file each.
A job counts as done when its result.json exists, so an interrupted batch resumes where it stopped.

    python -m scripts.run_jobs run --name seeds5 --arms real,orig,fixed --folds dev0-dev5 --seeds 0-4 \
        --l-freq 5.0
    python -m scripts.run_jobs run --name seeds5 --jobs jobs.csv --l-freq 5.0   # columns arm,fold,seed
    python -m scripts.run_jobs status --name seeds5 --arms real --folds dev0-dev5 --seeds 0-4

Arms (the fake-training test's, scripts/sim_fake_training.py):
  real   real training people only, exactly as `main.py baseline`
  orig   real + 40 fake people x 200 trials (cache/faketrain/orig/<fold>.npz, every simulator flag off)
  fixed  real + the same fake people with the fixes (cache/faketrain/fixed/<fold>.npz)
Arms of the Erase run (scripts/erase.py), arm 2's first-20 pipeline:
  erase_p          EEGNet + subject head behind a gradient reversal layer, DANN schedule, maximum strength 1.0
  erase_r          the same model, subject head trained, no reversal (its gradient does not reach the backbone)
Arm of the mirror-twin run (scripts/twin.py; the v3_off input with a mirror-symmetric scaler):
  twin             our EEGNet backbone, every spatial filter used as it is and mirrored, decision = difference
  mirror_aug       control: the v3_off network trained with a mirrored, label-flipped copy of every training trial
Arms of the Adapt v3 run (scripts/adapt_v3.py; whitened input, running reference at test):
  v3_off           our EEGNet backbone alone (alignment alone, the matched control)
  v3               + a reader of the recording's own unlabelled trials (eegproj/models/adapt3.py)
  v3_band          v3 with whitening per band (eegproj/bands.py)
Arms of the dial-conditioned Adapt run (scripts/adapt_m.py):
  dial             arm T: EEGNet input pipeline as `real`, conditioned on measured rest dials (eegproj/dials.py)
  oracle_plain / oracle_true / oracle_shuffled   fake people only (--fold fakes): EEGNet; the dial conditioning
                   fed true dials; fed dials deranged between fakes
Arms of the Adapt comparison (Stage 4; real people only):
  ea         EEGNet + Euclidean alignment per person and session, from that person's own trials, no labels
  reststd    EEGNet, each person's channels divided by their own rest standard deviation (same session)
  adapt_off  Adapt backbone (our own EEGNet, eegproj/models/adapt.py) with conditioning disabled
  adapt      Adapt network: rest features (eegproj/rest_features.py; training people session 1, 20 s windows
             drawn per epoch; validation / test people session 2, full recording; standardised with the fold's
             training people) looked up by subject on the device. After training, the test people are also
             scored with swapped rest (each gets the next test person's features in the fold's sorted list,
             cyclically): per_subject_swapped.csv. Evaluation only.
The ChannelScaler is fitted on the (transformed) real training trials only and applied to everything. Validation
and test are real people, session 2. The seed is used as `main.py baseline` uses its seed (model init and fit). Earlier
runs used seed = fold index (dev0 -> 0, ..., dev5 -> 5), so (real, dev3, 3) reproduces eegnet_dev_hp5's dev3.

Output, per job: results/jobs/<name>/<arm>/<fold>_seed<seed>/{ckpt.pt, history.json, per_subject.csv,
result.json}; logs: results/jobs/<name>/logs/<arm>_<fold>_seed<seed>.log (appended on each attempt).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path("results/jobs")
V2_ARMS = ("ea_rest", "ea_first20", "adapt2", "adapt2_const")     # Adapt v2 run
DIAL_ARMS = ("dial", "oracle_plain", "oracle_true", "oracle_shuffled")   # dial-conditioned Adapt
ERASE_ARMS = ("erase_p", "erase_r")                 # Erase (scripts/erase.py)
V3_ARMS = ("v3_off", "v3", "v3_band")               # Adapt v3 (scripts/adapt_v3.py)
TWIN_ARMS = ("twin", "mirror_aug")                               # mirror-twin EEGNet (scripts/twin.py)
PLAIN_ARMS = ("plain_off", "plain_v3", "plain_twin")             # plain-input batch: no whitening
ARMS = (("real", "orig", "fixed", "ea", "reststd", "adapt_off", "adapt") + V2_ARMS + DIAL_ARMS + ERASE_ARMS
        + V3_ARMS + TWIN_ARMS + PLAIN_ARMS)
SIGMA_MIX = 0.1                      # Adapt v2 mixing strength: M = I + SIGMA_MIX * N (pre-registered, not tuned)
_ONE_EXTRA: list[str] = []           # extra arguments `run` passes to every `one` (e.g. --ref)
ADAPT_ARMS = ("adapt_off", "adapt")
FAKE_ARMS = ("orig", "fixed")
FAKE_DIR = Path("cache/faketrain")


@dataclass(frozen=True)
class Job:
    arm: str
    fold: str
    seed: int

    @property
    def tag(self) -> str:
        return f"{self.arm}_{self.fold}_seed{self.seed}"


def job_dir(run_dir: Path, job: Job) -> Path:
    return Path(run_dir) / job.arm / f"{job.fold}_seed{job.seed}"


def is_done(run_dir: Path, job: Job) -> bool:
    return (job_dir(run_dir, job) / "result.json").exists()


def pending(run_dir: Path, jobs: list[Job]) -> list[Job]:
    """Jobs without a result.json, duplicates dropped, order kept."""
    seen, out = set(), []
    for j in jobs:
        if j not in seen and not is_done(run_dir, j):
            out.append(j)
        seen.add(j)
    return out


def _expand(spec: str, prefix: str = "") -> list[str]:
    """'dev0-dev2,dev5' -> dev0 dev1 dev2 dev5; '0-2,7' -> 0 1 2 7."""
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        if b:
            lo, hi = int(a[len(prefix):]), int(b[len(prefix):])
            out += [f"{prefix}{i}" for i in range(lo, hi + 1)]
        else:
            out.append(a)
    return out


def parse_jobs(arms: str | None = None, folds: str | None = None, seeds: str | None = None,
               jobs_file: str | None = None) -> list[Job]:
    if jobs_file:
        with open(jobs_file) as f:
            jobs = [Job(r["arm"].strip(), r["fold"].strip(), int(r["seed"])) for r in csv.DictReader(f)]
    else:
        jobs = [Job(a, f, int(s)) for a in arms.split(",") for f in _expand(folds, "dev")
                for s in _expand(seeds)]
    bad = [j for j in jobs if j.arm not in ARMS]
    if bad:
        raise ValueError(f"unknown arm in {bad}; arms are {ARMS}")
    return jobs


def default_cmd(job: Job, run_dir: Path, l_freq: float) -> list[str]:
    return [sys.executable, "-m", "scripts.run_jobs", "one", "--arm", job.arm, "--fold", job.fold,
            "--seed", str(job.seed), "--l-freq", str(l_freq), "--out", str(job_dir(run_dir, job))] + _ONE_EXTRA


def run(jobs: list[Job], run_dir: Path, n_parallel: int, l_freq: float, stagger: float = 0.0,
        cmd_for=default_cmd, poll: float = 1.0) -> dict:
    """Run the pending jobs, at most n_parallel at once. Returns {"skipped", "done", "failed"} (job tags)."""
    run_dir = Path(run_dir)
    todo = pending(run_dir, jobs)
    skipped = sorted({j.tag for j in jobs} - {j.tag for j in todo})
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    print(f"{len(set(jobs))} jobs: {len(skipped)} already done (skipped), {len(todo)} to run, "
          f"{n_parallel} at a time -> {run_dir}", flush=True)
    running: dict = {}
    done, failed = [], []
    t_last = -1e9
    try:
        while todo or running:
            while todo and len(running) < n_parallel and time.time() - t_last >= stagger:
                job = todo.pop(0)
                log = open(run_dir / "logs" / f"{job.tag}.log", "a")
                log.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} start {job}\n")
                log.flush()
                running[job] = (subprocess.Popen(cmd_for(job, run_dir, l_freq), stdout=log,
                                                 stderr=subprocess.STDOUT), log, time.time())
                t_last = time.time()
                print(f"  start {job.tag}", flush=True)
            for job, (p, log, t0) in list(running.items()):
                if p.poll() is not None:
                    ok = p.returncode == 0 and is_done(run_dir, job)
                    log.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} exit {p.returncode}"
                              f"{'' if ok else ' (no result.json: will rerun next time)'}\n")
                    log.close()
                    (done if ok else failed).append(job.tag)
                    print(f"  {'done' if ok else 'FAILED'} {job.tag} ({time.time() - t0:.0f} s, exit {p.returncode})",
                          flush=True)
                    del running[job]
            time.sleep(poll)
    except KeyboardInterrupt:
        for job, (p, log, _) in running.items():
            p.terminate()
        for job, (p, log, _) in running.items():
            p.wait()
            log.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} interrupted\n")
            log.close()
        raise
    print(f"finished: {len(done)} done, {len(failed)} failed, {len(skipped)} skipped", flush=True)
    return {"skipped": skipped, "done": done, "failed": failed}


# One job

def train_one(arm: str, fold_name: str, seed: int, l_freq: float, out: Path, cache_dir: str = "cache"):
    import numpy as np
    import pandas as pd
    import torch

    from eegproj.align import euclidean_align, rescale_by_rest_std
    from eegproj.checkpoint import save_checkpoint
    from eegproj.data import PreprocConfig, load_subject
    from eegproj.folds import ALL_SUBJECTS, ChannelScaler, dev_folds
    from eegproj.models import build_model
    from eegproj.models.adapt import RestTable, count_parameters
    from eegproj.rest_features import fold_rest_features
    from eegproj.train import TrainConfig, TrialDataset, fit, get_device, make_batches, predict

    t_start = time.time()
    out = Path(out)
    pre = PreprocConfig(l_freq=l_freq)
    fold = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}[fold_name]     # as main.py baseline --folds dev
    # Per-person, per-session, label-free input transform of the comparison arms (before the ChannelScaler).
    transform = {"ea": lambda d: euclidean_align(d["X"]),
                 "reststd": lambda d: rescale_by_rest_std(d["X"], d["rest"])}.get(arm, lambda d: d["X"])
    rests = {}                                                                    # rest of the session used

    def stack(people, session):                                                   # one person in memory at a time
        Xs, ys, ss = [], [], []
        for s in people:
            d = load_subject(s, pre, cache_dir)[session]
            Xs.append(transform(d)); ys.append(d["y"]); ss.append(np.full(len(d["y"]), s))
            if arm == "adapt":
                rests[(s, session)] = d["rest"]
            del d
        return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)

    Xtr, ytr, str_ = stack(fold.train, "1")
    scaler = ChannelScaler().fit(Xtr)                                              # real training trials only
    n_chans, n_times = Xtr.shape[1:]
    Xtr = scaler.transform(Xtr)
    fake = None
    if arm in FAKE_ARMS:
        if l_freq != 5.0:
            raise SystemExit(f"the {arm} fake people were made with 5 Hz preprocessing; got --l-freq {l_freq}")
        fake = FAKE_DIR / arm / f"{fold_name}.npz"
        z = np.load(fake)
        assert len(z["y"]) == len(ytr), "fake trials must match the real training trials 1:1"
        n_fake_people = len(z["y"]) // 200
        Xtr = np.concatenate([Xtr, scaler.transform(z["X"])])
        str_ = np.concatenate([str_, -1 - np.repeat(np.arange(n_fake_people), 200)])   # fake people: -1, -2, ...
        ytr = np.concatenate([ytr, z["y"]])
        del z
    tr = TrialDataset(Xtr, ytr, str_)
    Xva, yva, sva = stack(fold.val, "2")
    Xte, yte, ste = stack(fold.test, "2")
    va = TrialDataset(scaler.transform(Xva), yva, sva)
    te = TrialDataset(scaler.transform(Xte), yte, ste)
    device = get_device()

    torch.manual_seed(seed)
    model_kw = {"n_chans": n_chans, "n_times": n_times, "sfreq": pre.sfreq}
    model_name = "eegnet"
    rest_meta = {}
    if arm in ADAPT_ARMS:
        model_name = "adapt"
        model_kw["conditioning"] = arm == "adapt"
    model = build_model(model_name, **model_kw)
    if arm == "adapt":
        tw, fixed, rsc = fold_rest_features(lambda s, sess: rests[(s, sess)], fold.train, fold.val + fold.test,
                                            pre.sfreq)
        model.attach_rest(RestTable(fixed, tw, device=device, seed=seed))
        rest_meta = {"rest_mean": rsc.mean_.tolist(), "rest_std": rsc.std_.tolist(),
                     "rest_windows_per_person": int(next(iter(tw.values())).shape[0])}
        rests.clear()
    n_params = count_parameters(model)
    cfg = TrainConfig(seed=seed)
    print(f"{arm} {fold_name} seed {seed}: {len(ytr)} training trials, val {fold.val}, test {fold.test}, "
          f"l_freq {l_freq}, {cfg}, on {device}, parameters {n_params}", flush=True)
    t0 = time.time()
    model, info = fit(model, tr, va, cfg, device)
    t_fit = time.time() - t0
    p, y, s = predict(model, make_batches(te, 256, device), device)

    out.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out / "ckpt.pt", model, scaler, {
        "model": model_name, "model_kw": model_kw, "fold": fold_name, "repeat": 0, "seed": seed, "arm": arm,
        "train": fold.train, "val": fold.val, "test": fold.test, "preproc": pre.__dict__, "best": info["best"],
        "fake_file": str(fake) if fake else None, **rest_meta})
    (out / "history.json").write_text(json.dumps(info["history"]))
    rows = [{"arm": arm, "seed": seed, "fold": fold_name, "subject": int(u),
             "acc": float((p[s == u] == y[s == u]).mean()), "n_trials": int((s == u).sum()),
             "best_epoch": info["best"]["epoch"], "val_acc": info["best"]["val_acc"]} for u in np.unique(s)]
    pd.DataFrame(rows).to_csv(out / "per_subject.csv", index=False)
    extra = {}
    if arm == "adapt":                       # evaluation only: each test person gets another test person's rest
        table = model.rest.table
        order = sorted(fold.test)
        donor = {a: order[(i + 1) % len(order)] for i, a in enumerate(order)}
        own = table[torch.as_tensor(order, device=table.device)].clone()
        table[torch.as_tensor(order, device=table.device)] = table[torch.as_tensor([donor[a] for a in order],
                                                                                    device=table.device)]
        p2, y2, s2 = predict(model, make_batches(te, 256, device), device)
        table[torch.as_tensor(order, device=table.device)] = own
        assert (y2 == y).all() and (s2 == s).all()
        sw = [{"arm": "adapt_swapped", "seed": seed, "fold": fold_name, "subject": int(u), "donor": donor[int(u)],
               "acc": float((p2[s2 == u] == y2[s2 == u]).mean()), "n_trials": int((s2 == u).sum())}
              for u in np.unique(s2)]
        pd.DataFrame(sw).to_csv(out / "per_subject_swapped.csv", index=False)
        extra["test_acc_swapped"] = float(np.mean([r["acc"] for r in sw]))
    result = {"arm": arm, "fold": fold_name, "seed": seed, "l_freq": l_freq, "best": info["best"],
              "epochs_run": len(info["history"]), "test_acc": float(np.mean([r["acc"] for r in rows])),
              **extra, "parameters": n_params,
              "fit_s": t_fit, "wall_s": time.time() - t_start, "train_config": cfg.__dict__}
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out / "result.json")                  # written last: its presence means the job is done
    print(f"  -> test acc {result['test_acc']:.4f} (best epoch {info['best']['epoch']}, "
          f"{result['epochs_run']} epochs, fit {t_fit:.0f} s)", flush=True)


def train_one_v2(arm: str, fold_name: str, seed: int, l_freq: float, out: Path, ref: str = "first20",
                 cache_dir: str = "cache"):
    """Adapt v2 run's arms. Every person and session:
    the first 20 trials (60 s, recording order) are never trained on or scored; trials 21-200 are the trials.
    Alignment input stage: trials whitened with R^(-1/2) of the person's own reference of the same session:
      ea_rest       the 60 s rest recording
      ea_first20    the first 20 trials (unlabelled)
      adapt2        `ref` (first20 unless the pre-registered rule picked rest), + Adapt v2 conditioning on the
                    aligned, scaled reference and random spatial mixing in training (eegproj/models/adapt2.py)
      adapt2_const  as adapt2, but the conditioning reads the training people's average reference for everyone
                    (the person's own reference still sets the alignment)
    Training people: session 1; validation and test people: session 2 (validation also scored on trials 21-200).
    adapt2 also writes per_subject_swapped.csv: each test person's conditioning reads the next test person's
    reference (fold's sorted list, cyclic), alignment unchanged. Evaluation only."""
    import numpy as np
    import pandas as pd
    import torch

    from eegproj.align import N_REF_TRIALS, align, reference_matrix, split_reference
    from eegproj.checkpoint import save_checkpoint
    from eegproj.data import PreprocConfig, load_subject
    from eegproj.folds import ALL_SUBJECTS, ChannelScaler, dev_folds
    from eegproj.models import build_model
    from eegproj.models.adapt import count_parameters
    from eegproj.models.adapt2 import RefTable, count_parameters_v2
    from eegproj.ref_features import RefStandardiser, band_cross_spectra, log_power
    from eegproj.train import TrainConfig, TrialDataset, fit, get_device, make_batches, predict

    t_start = time.time()
    out = Path(out)
    pre = PreprocConfig(l_freq=l_freq)
    fold = {f.name: f for f in dev_folds(ALL_SUBJECTS, n_val=5)}[fold_name]
    ref_kind = {"ea_rest": "rest", "ea_first20": "first20"}.get(arm, ref)
    if ref_kind not in ("first20", "rest"):
        raise SystemExit(f"unknown reference {ref_kind}")
    adaptive = arm in ("adapt2", "adapt2_const")
    aligned_refs = {}

    def stack(people, session):                                                   # one person in memory at a time
        Xs, ys, ss = [], [], []
        for s in people:
            d = load_subject(s, pre, cache_dir)[session]
            ref_trials, X_use = split_reference(d["X"])
            _, y_use = split_reference(d["y"])
            ref_data = d["rest"] if ref_kind == "rest" else ref_trials
            W = reference_matrix(ref_data)
            Xs.append(align(X_use, W)); ys.append(y_use); ss.append(np.full(len(y_use), s))
            if adaptive:
                aligned_refs[s] = align(ref_data, W)
            del d
        return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)

    Xtr, ytr, str_ = stack(fold.train, "1")
    scaler = ChannelScaler().fit(Xtr)                                              # aligned training trials only
    n_chans, n_times = Xtr.shape[1:]
    tr = TrialDataset(scaler.transform(Xtr), ytr, str_)
    del Xtr
    Xva, yva, sva = stack(fold.val, "2")
    Xte, yte, ste = stack(fold.test, "2")
    va = TrialDataset(scaler.transform(Xva), yva, sva)
    te = TrialDataset(scaler.transform(Xte), yte, ste)
    device = get_device()

    torch.manual_seed(seed)
    model_kw = {"n_chans": n_chans, "n_times": n_times, "sfreq": pre.sfreq}
    model_name = "adapt2" if adaptive else "eegnet"
    model = build_model(model_name, **model_kw)
    extra_meta = {"ref": ref_kind, "n_ref_trials": N_REF_TRIALS, "scored_trials": "21-200"}
    if adaptive:
        def scaled(r):
            return scaler.transform(r) if r.ndim == 3 else scaler.transform(r[None])[0]
        S = {s: band_cross_spectra(scaled(r), pre.sfreq) for s, r in aligned_refs.items()}
        aligned_refs.clear()
        rsc = RefStandardiser().fit([log_power(S[s]) for s in fold.train])
        if arm == "adapt2_const":
            S_bar = np.mean([S[s] for s in fold.train], axis=0)
            S = {s: S_bar for s in S}
        model.attach_ref(RefTable(S, rsc.mean_, rsc.std_, train_ids=fold.train, device=device, seed=seed,
                                  sigma=SIGMA_MIX, scale=scaler.std_.ravel()))
        extra_meta.update({"ref_mean": rsc.mean_.tolist(), "ref_std": rsc.std_.tolist(), "sigma_mix": SIGMA_MIX,
                           "constant_reference": arm == "adapt2_const"})
    n_params = count_parameters_v2(model) if adaptive else count_parameters(model)
    cfg = TrainConfig(seed=seed)
    print(f"{arm} {fold_name} seed {seed}: ref {ref_kind}, {len(ytr)} training trials (21-200), val {fold.val}, "
          f"test {fold.test}, l_freq {l_freq}, {cfg}, on {device}, parameters {n_params}", flush=True)
    t0 = time.time()
    model, info = fit(model, tr, va, cfg, device)
    t_fit = time.time() - t0
    p, y, s = predict(model, make_batches(te, 256, device), device)

    out.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out / "ckpt.pt", model, scaler, {
        "model": model_name, "model_kw": model_kw, "fold": fold_name, "repeat": 0, "seed": seed, "arm": arm,
        "train": fold.train, "val": fold.val, "test": fold.test, "preproc": pre.__dict__, "best": info["best"],
        **extra_meta})
    (out / "history.json").write_text(json.dumps(info["history"]))
    rows = [{"arm": arm, "seed": seed, "fold": fold_name, "subject": int(u),
             "acc": float((p[s == u] == y[s == u]).mean()), "n_trials": int((s == u).sum()),
             "best_epoch": info["best"]["epoch"], "val_acc": info["best"]["val_acc"]} for u in np.unique(s)]
    pd.DataFrame(rows).to_csv(out / "per_subject.csv", index=False)
    extra = {}
    if arm == "adapt2":                    # evaluation only: conditioning reads another test person's reference
        order = sorted(fold.test)
        donor = {a: order[(i + 1) % len(order)] for i, a in enumerate(order)}
        old = model.ref.replace(order, [donor[a] for a in order])
        p2, y2, s2 = predict(model, make_batches(te, 256, device), device)
        model.ref.restore(order, old)
        assert (y2 == y).all() and (s2 == s).all()
        sw = [{"arm": "adapt2_swapped", "seed": seed, "fold": fold_name, "subject": int(u), "donor": donor[int(u)],
               "acc": float((p2[s2 == u] == y2[s2 == u]).mean()), "n_trials": int((s2 == u).sum())}
              for u in np.unique(s2)]
        pd.DataFrame(sw).to_csv(out / "per_subject_swapped.csv", index=False)
        extra["test_acc_swapped"] = float(np.mean([r["acc"] for r in sw]))
    result = {"arm": arm, "fold": fold_name, "seed": seed, "l_freq": l_freq, "ref": ref_kind,
              "best": info["best"], "epochs_run": len(info["history"]),
              "test_acc": float(np.mean([r["acc"] for r in rows])), **extra, "parameters": n_params,
              "fit_s": t_fit, "wall_s": time.time() - t_start, "train_config": cfg.__dict__}
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out / "result.json")
    print(f"  -> test acc {result['test_acc']:.4f} (best epoch {info['best']['epoch']}, "
          f"{result['epochs_run']} epochs, fit {t_fit:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "status"):
        r = sub.add_parser(name)
        r.add_argument("--name", required=True, help="batch name: results/jobs/<name>")
        r.add_argument("--arms", default="real")
        r.add_argument("--folds", default="dev0-dev5")
        r.add_argument("--seeds", default="0")
        r.add_argument("--jobs", help="CSV with columns arm,fold,seed (instead of --arms/--folds/--seeds)")
        if name == "run":
            r.add_argument("--l-freq", type=float, required=True, help="high-pass edge, passed explicitly")
            r.add_argument("--parallel", type=int, default=1,
                           help="jobs at once (default 1: on the T4 one EEGNet run keeps the GPU ~96%% busy, "
                                "and 3-8 at once gave the same runs per hour)")
            r.add_argument("--stagger", type=float, default=5.0,
                           help="seconds between starts, so the loading peaks do not coincide")
            r.add_argument("--ref", choices=["first20", "rest"], default="first20",
                           help="Adapt v2 arms only: the reference that sets alignment and conditioning")
    o = sub.add_parser("one", help="one job (called by run)")
    o.add_argument("--arm", choices=ARMS, required=True)
    o.add_argument("--fold", required=True)
    o.add_argument("--seed", type=int, required=True)
    o.add_argument("--l-freq", type=float, required=True)
    o.add_argument("--out", required=True)
    o.add_argument("--ref", choices=["first20", "rest"], default="first20", help="Adapt v2 arms only")
    args = ap.parse_args()
    if args.cmd == "one":
        if args.arm in V2_ARMS:
            train_one_v2(args.arm, args.fold, args.seed, args.l_freq, Path(args.out), ref=args.ref)
        elif args.arm in ERASE_ARMS:            # scripts/erase.py: EEGNet + subject head behind gradient reversal
            from scripts.erase import train_erase
            train_erase(args.arm, args.fold, args.seed, args.l_freq, Path(args.out))
        elif args.arm == "plain_twin":          # the mirror-twin on the plain input (no whitening)
            from scripts.twin import train_twin
            train_twin(args.fold, args.seed, args.l_freq, Path(args.out), plain=True)
        elif args.arm in V3_ARMS + PLAIN_ARMS:  # scripts/adapt_v3.py: Adapt v3, its control, whitening per band;
                                                # plain_off / plain_v3: v3_off / v3 on the plain input
            from scripts.adapt_v3 import train_v3
            train_v3(args.arm, args.fold, args.seed, args.l_freq, Path(args.out))
        elif args.arm in TWIN_ARMS:             # scripts/twin.py: mirror-twin EEGNet on the v3_off input
            from scripts.twin import train_aug, train_twin
            (train_twin if args.arm == "twin" else train_aug)(args.fold, args.seed, args.l_freq, Path(args.out))
        elif args.arm == "dial":                # scripts/adapt_m.py: arm T (real people, dev folds)
            from scripts.adapt_m import train_dial
            train_dial(args.fold, args.seed, args.l_freq, Path(args.out))
        elif args.arm in DIAL_ARMS:             # oracle arms: fake people only (fold "fakes")
            from scripts.adapt_m import train_oracle
            if args.fold != "fakes" or args.l_freq != 5.0:
                raise SystemExit("oracle arms take --fold fakes and --l-freq 5.0 (the fakes were made at 5 Hz)")
            train_oracle(args.arm, args.seed, Path(args.out))
        else:
            train_one(args.arm, args.fold, args.seed, args.l_freq, Path(args.out))
        return
    if args.cmd == "run":
        _ONE_EXTRA[:] = ["--ref", args.ref]
    jobs = parse_jobs(args.arms, args.folds, args.seeds, args.jobs)
    run_dir = ROOT / args.name
    if args.cmd == "status":
        todo = pending(run_dir, jobs)
        print(f"{len(set(jobs))} jobs, {len(set(jobs)) - len(todo)} done, {len(todo)} pending")
        for j in todo:
            print(f"  pending {j.tag}")
        return
    res = run(jobs, run_dir, args.parallel, args.l_freq, args.stagger)
    sys.exit(1 if res["failed"] else 0)


if __name__ == "__main__":
    main()
