# How can we improve EEGNet? Cross-Subject Motor Imagery Decoding: Person Adaptation, Person Erasure, and Mirror Symmetry

CS230 final project: cross-subject decoding of left- against right-hand motor imagery from EEG (OpenBMI, with a
held-out test on Dreyer2023).

## Results

Accuracy (%), mean of 18 networks (6 folds × 3 seeds); chance is 50%. "Aligned" means each person's trials are
whitened with their own unlabelled trials. ★ marks our novel network. Gains are against EEGNet on the same input.

**OpenBMI (54 people, development folds)**

| network | plain input | aligned input |
|---|---|---|
| EEGNet (baseline) | 71.4 | 77.0 |
| Adapt v1 ² | 71.1 (−0.5) | – |
| Adapt-M ² | 71.5 (−0.1) | – |
| Adapt v2 ¹ | – | 74.9 (+0.3) |
| Erase ¹ | – | 73.8 (−0.75) |
| Adapt v3 | 74.1 (+2.7) | 77.2 (+0.2) |
| ★ **Mirror-twin** | **75.0 (+3.6)** | **78.1 (+1.15)** |

¹ Aligned with the first 20 trials only; EEGNet on that input scores 74.5.

² Gain is against the EEGNet runs trained alongside these networks, which score 71.6.

**Dreyer2023 (87 people, held-out test: same networks, no retraining)**

| network | plain input | aligned input |
|---|---|---|
| EEGNet (baseline) | 64.6 | 68.9 |
| Adapt v3 | 67.2 (+2.6) | 69.6 (+0.7) |
| ★ **Mirror-twin** | 66.7 (+2.0) | **69.9 (+1.0)** |

## Setup

```bash
conda env create -f environment.yml
conda activate eeg
python -m pytest -q        # synthetic data, no download needed
```

## Layout

```
eegproj/          data loading, folds, training loop, simulator
eegproj/models/   EEGNet backbone, Adapt v1-v3, Adapt-M (dial_adapt), Erase, mirror-twin
scripts/          training batches, evaluation, comparisons
analysis/         error analysis behind the report's discussion
tests/            unit tests
results/          one input file (dial_adapt/dials.csv); every run writes its outputs here
```

## Data

OpenBMI downloads through MOABB on first use (about 60 GB for all 54 people). Build the preprocessed cache once:

```bash
python -m scripts.data_build_cache --l-freq 5.0
```

## Running a model

Each command trains one network on one fold with one seed and writes the checkpoint, predictions and accuracy
to the `--out` folder. Folds are `dev0` to `dev5`.

```bash
# EEGNet baseline
python -m scripts.run_jobs one --arm real --fold dev0 --seed 0 --l-freq 5.0 --out runs/eegnet

# Adapt v1 (conditioned on the rest recording)
python -m scripts.run_jobs one --arm adapt --fold dev0 --seed 0 --l-freq 5.0 --out runs/adapt_v1

# Adapt v2 (aligned input, conditioned on the first 20 trials)
python -m scripts.run_jobs one --arm adapt2 --fold dev0 --seed 0 --l-freq 5.0 --out runs/adapt_v2

# Adapt-M (conditioned on dials measured from rest)
python -m scripts.run_jobs one --arm dial --fold dev0 --seed 0 --l-freq 5.0 --out runs/adapt_m

# Adapt v3 (reads the session's earlier trials)
python -m scripts.run_jobs one --arm v3 --fold dev0 --seed 0 --l-freq 5.0 --out runs/adapt_v3

# Erase (subject classifier behind gradient reversal)
python -m scripts.run_jobs one --arm erase_p --fold dev0 --seed 0 --l-freq 5.0 --out runs/erase

# Mirror-twin EEGNet
python -m scripts.run_jobs one --arm twin --fold dev0 --seed 0 --l-freq 5.0 --out runs/twin
```

## Replicating the reported results

Every reported number is the mean over 6 folds x 3 seeds, scored on trials 21-200 of each test person's second
session. Train a batch, then run its comparison command, which prints the accuracy table and the paired
differences with 95% bootstrap intervals. One run takes 4 to 9 minutes on an A10G; a batch resumes where it
stopped. Run the steps in order (later comparisons read earlier batches).

```bash
# EEGNet baseline networks (used by the simulator steps)
python main.py baseline --model eegnet --folds dev --l-freq 5.0 --name eegnet_dev_hp5

# EEGNet, alignment, Adapt v1
python -m scripts.run_jobs run --name adapt --arms real,ea,reststd,adapt_off,adapt --folds dev0-dev5 --seeds 0-2 --l-freq 5.0
python -m scripts.adapt_v1_compare

# Adapt v2 and its controls
python -m scripts.run_jobs run --name adapt_v2 --arms ea_rest,ea_first20,adapt2,adapt2_const --folds dev0-dev5 --seeds 0-2 --l-freq 5.0
python -m scripts.adapt_v2_baselines
python -m scripts.adapt_v2_compare --phase 2

# Adapt-M
python -m scripts.run_jobs run --name dial_adapt --arms dial --folds dev0-dev5 --seeds 0-2 --l-freq 5.0
python -m scripts.adapt_m compare

# Erase and its control
python -m scripts.run_jobs run --name erase --arms erase_p,erase_r --folds dev0-dev5 --seeds 0-2 --l-freq 5.0
python -m scripts.erase probe
python -m scripts.erase compare

# Adapt v3 and alignment alone (aligned input)
python -m scripts.run_jobs run --name adapt_v3 --arms v3_off,v3,v3_band --folds dev0-dev5 --seeds 0-2 --l-freq 5.0
python -m scripts.adapt_v3 compare

# Mirror-twin and the mirrored-copy control (aligned input)
python -m scripts.run_jobs run --name twin --arms twin,mirror_aug --folds dev0-dev5 --seeds 0-2 --l-freq 5.0
python -m scripts.twin compare

# EEGNet, Adapt v3 and mirror-twin on plain input
python -m scripts.run_jobs run --name plain --arms plain_off,plain_twin,plain_v3 --folds dev0-dev5 --seeds 0-2 --l-freq 5.0
python -m scripts.plain_input mirror
python -m scripts.plain_input rescore-v1
python -m scripts.plain_input compare

# Held-out test on Dreyer2023 (no training)
python -m scripts.dreyer_download
python -m scripts.dreyer_test preprocess
python -m scripts.dreyer_test score
python -m scripts.dreyer_test analyse
python -m scripts.plain_input dreyer
python -m scripts.plain_input dreyer-analyse

# Hyperparameter search: two search stages on three folds, chosen on the validation people,
# then the chosen settings against the defaults on the test people
python -m scripts.hp_search run --stage scripts/hp_stages/stage1.json --folds dev0,dev2,dev4 --seeds 0
python -m scripts.hp_search summary --stage scripts/hp_stages/stage1.json --folds dev0,dev2,dev4 --seeds 0
python -m scripts.hp_search run --stage scripts/hp_stages/stage2.json --folds dev0,dev2,dev4 --seeds 0
python -m scripts.hp_search run --stage scripts/hp_stages/stage2c.json --folds dev0,dev2,dev4 --seeds 0
python -m scripts.hp_search summary --stage scripts/hp_stages/stage2.json --base-stage scripts/hp_stages/stage1.json --folds dev0,dev2,dev4 --seeds 0
python -m scripts.hp_search run --stage scripts/hp_stages/stage2.json --folds dev1,dev3,dev5 --seeds 0
python -m scripts.hp_search run --stage scripts/hp_stages/stage2c.json --folds dev1,dev3,dev5 --seeds 0
python -m scripts.hp_search confirm --chosen '{"v3_off":"lr3e-3","v3":"anneal40","twin":"lr1e-2"}' --seeds 0
```

### Error analysis

These read the Adapt v3 batch's stored predictions and the 5 Hz cache; outputs go to `results/analysis/`.

```bash
python -m analysis.error_breakdown       # errors by person: 22 of 54 below 75%, 66% of all errors
python -m analysis.own_label_decoders    # classical decoders trained on each person's own labels
python -m analysis.rest_vs_task          # between-person spread removed by a rest or a task reference
```

### Simulator

The dial test scores synthetic people with the frozen EEGNet baseline networks, changing one property at a
time. Its report prints the first dial test (0.5 Hz high-pass) alongside, so that one is run first.

```bash
# extra caches: long window at 5 Hz, and the 0.5 Hz cache
python -m scripts.data_build_cache --l-freq 5.0 --tmin -1.5 --tmax 3.5
python -m scripts.data_build_cache --l-freq 0.5

# first dial test (0.5 Hz networks)
python main.py baseline --model eegnet --folds dev --name eegnet_dev
python main.py dialtest --name dialtest_eegnet
python main.py reality --name reality_eegnet

# simulator fits for the 5 Hz networks
python -m scripts.sim_scorecard --ckpt results/eegnet_dev_hp5 --root results/hp5 fake baseline --name B0_baseline
python -m scripts.sim_scorecard --ckpt results/eegnet_dev_hp5 --root results/hp5 calibrate_onset

# dial test (falls of 25, 21 and 17 points) and the same properties measured on real people
for d in mu_freq erd_depth erd_onset noise_slope gain_sd; do
    python -m scripts.sim_dial_test sweep --dial $d --l-freq 5.0
done
python -m scripts.sim_dial_test fake --l-freq 5.0
python -m scripts.sim_dial_test real --l-freq 5.0
python -m scripts.sim_dial_test report

# EEGNet with synthetic people added to training (-2.5 points)
for a in orig fixed; do
    python -m scripts.sim_fake_training gen --arm $a
    for k in 0 1 2 3 4 5; do python -m scripts.sim_fake_training train --arm $a --fold dev$k; done
    python -m scripts.sim_fake_training collect --arm $a
done
python -m scripts.sim_fake_training compare
```

Add `--parallel 3` to a `run_jobs run` command to train three jobs at once (needs NVIDIA MPS).
