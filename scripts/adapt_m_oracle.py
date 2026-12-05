"""POST HOC, evaluation only (not pre-registered): oracle networks (true / shuffled arms) scored on the 60 test fakes
with different test-time dials. No training. Output: results/dial_adapt/oracle/posthoc_eval.csv"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eegproj.checkpoint import load_checkpoint
from eegproj.models.dial_adapt import DialTable
from eegproj.train import TrialDataset, get_device, make_batches, predict
from scripts.adapt_m import ORACLE, true_dials

device = get_device()
fakes = pd.read_csv(ORACLE / "fakes.csv")
trmask = (fakes.split == "train").values
g, p = true_dials(fakes, trmask)
test_ids = fakes.fake[fakes.split == "test"].values.astype(int)
X = np.load(ORACLE / "test_X.npy", mmap_mode="r")
y = np.load(ORACLE / "test_y.npy")
s = np.load(ORACLE / "test_subject.npy")
order = sorted(test_ids)
nxt = {a: order[(i + 1) % len(order)] for i, a in enumerate(order)}        # cyclic, as for real people
avg_g, avg_p = g[trmask].mean(0), p[trmask].mean(0)                         # training average (~0, flag 1)
rows, cond = [], []
for arm in ("oracle_true", "oracle_shuffled"):
    for seed in (0, 1, 2):
        d = Path(f"results/jobs/dial_adapt/{arm}/fakes_seed{seed}")
        model, scaler, meta = load_checkpoint(d / "ckpt.pt", device)
        trained_donor = {int(k): int(v) for k, v in meta["donor"].items()}
        Xd = torch.from_numpy(scaler.transform(np.asarray(X))).to(device)
        te = TrialDataset.from_tensors(Xd, torch.from_numpy(y), torch.from_numpy(s))
        conds = {"as_trained": {f: (g[trained_donor[f]], p[trained_donor[f]]) for f in test_ids},
                 "true": {f: (g[f], p[f]) for f in test_ids},
                 "next_fake": {f: (g[nxt[f]], p[nxt[f]]) for f in test_ids},
                 "train_average": {f: (avg_g, avg_p) for f in test_ids},
                 # added afterwards: which dial group carries the reliance
                 "next_global_own_power": {f: (g[nxt[f]], p[f]) for f in test_ids},
                 "own_global_next_power": {f: (g[f], p[nxt[f]]) for f in test_ids},
                 "avg_global_own_power": {f: (avg_g, p[f]) for f in test_ids},
                 "own_global_avg_power": {f: (g[f], avg_p) for f in test_ids}}
        for name, fixed in conds.items():
            model.attach_dials(DialTable(fixed, None, device=device, seed=seed))
            with torch.no_grad():
                p_, y_, s_ = predict(model, make_batches(te, 256, device), device)
            for u in np.unique(s_):
                rows.append({"arm": arm, "seed": seed, "dials": name, "fake": int(u),
                             "acc": float((p_[s_ == u] == y_[s_ == u]).mean())})
            if name == "true":
                idx = torch.as_tensor(order, device=device)
                with torch.no_grad():
                    gain, (st, ht), (ss, hs) = model.condition(*model.dials.lookup(idx))
                cond.append({"arm": arm, "seed": seed,
                             "gain_abs_dev_median": float((gain - 1).abs().median()),
                             "gain_sd_between_fakes": float(gain.std(dim=0).mean()),
                             "film_t_scale_abs_dev_mean": float((st - 1).abs().mean()),
                             "film_s_scale_abs_dev_mean": float((ss - 1).abs().mean()),
                             "film_t_scale_sd_between_fakes": float(st.std(dim=0).mean()),
                             "film_s_scale_sd_between_fakes": float(ss.std(dim=0).mean()),
                             "film_s_shift_abs_mean": float(hs.abs().mean())})
        del Xd, te
df = pd.DataFrame(rows)
out = Path("results/dial_adapt/oracle")
df.to_csv(out / "posthoc_eval.csv", index=False)
pd.DataFrame(cond).to_csv(out / "posthoc_conditioning.csv", index=False)
m = df.groupby(["arm", "dials", "seed"]).acc.mean().unstack("seed") * 100
m["mean"] = m.mean(axis=1)
print(m.round(2))
pm = df.groupby(["arm", "dials", "fake"]).acc.mean().unstack("dials") * 100
rng = np.random.default_rng(0)
for arm in ("oracle_true", "oracle_shuffled"):
    t = pm.loc[arm]
    for a, b in [("true", "next_fake"), ("true", "train_average"), ("true", "next_global_own_power"),
                 ("true", "own_global_next_power"), ("true", "avg_global_own_power"), ("true", "own_global_avg_power")]:
        dd = (t[a] - t[b]).values
        rng = np.random.default_rng(0)
        boot = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(10000)]
        print(arm, f"{a} vs {b}: {dd.mean():+.2f} [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]",
              f"higher {int((dd > 0).sum())} lower {int((dd < 0).sum())}")
print(pd.DataFrame(cond).round(4).to_string(index=False))
