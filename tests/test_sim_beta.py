"""Beta rhythm: off means the old simulator exactly; on means a second rhythm with its own drop."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from eegproj.sim import BETA_LINK_FACTOR, BETA_RANGES, DIAL_RANGES, Dials, sample_dials, simulate_person
from tests.test_sim import C3, C4, QUIET, toy_head

REF = json.loads((Path(__file__).parent / "data" / "sim_pre_beta.json").read_text())
N, REST = REF["n_trials"], REF["rest_seconds"]


def _hashes(p: dict) -> dict:
    h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    return {k: h(p[k]) for k in ("X", "y", "rest", "gain")}


def _expected(case: str) -> dict:
    return {k: REF["cases"][case][k] for k in ("X", "y", "rest", "gain")}


def _old_dials(case: str) -> Dials:
    return Dials(**REF["cases"][case]["dials"])        # pre-beta dial sets: beta fields take their defaults


def test_default_dials_have_beta_off():
    assert Dials().beta_uv == 0.0


@pytest.mark.parametrize("case", ["default_int_seed", "custom_int_seed"])
def test_beta_strength_zero_reproduces_pre_beta_output_exactly(case):
    # Other beta settings changed, strength 0: must not matter at all.
    d = replace(_old_dials(case), beta_uv=0.0, beta_freq=17.3, beta_bw=6.0, beta_erd_depth=0.9)
    seed = 0 if case == "default_int_seed" else 11
    assert _hashes(simulate_person(d, toy_head(), n_trials=N, rest_seconds=REST, seed=seed)) == _expected(case)


@pytest.mark.parametrize("s", range(3))
def test_sampling_without_beta_reproduces_pre_beta_dials_and_output_exactly(s):
    case = f"sampled_generator_seed{s}"
    rng = np.random.default_rng(s)
    d = sample_dials(rng)                               # flag off (default)
    assert d == _old_dials(case)
    assert _hashes(simulate_person(d, toy_head(), n_trials=N, rest_seconds=REST, seed=rng)) == _expected(case)


@pytest.mark.parametrize("link", ["independent", "linked"])
def test_sampling_with_beta_leaves_old_dials_and_old_noise_untouched(link):
    for s in range(3):
        case = f"sampled_generator_seed{s}"
        rng = np.random.default_rng(s)
        d = sample_dials(rng, with_beta=link)
        assert d.beta_uv > 0
        assert replace(d, beta_uv=0.0, beta_freq=20.0, beta_erd_depth=0.5) == _old_dials(case)
        # Same generator, beta strength set back to 0: everything simulate_person draws is unchanged.
        p = simulate_person(replace(d, beta_uv=0.0), toy_head(), n_trials=N, rest_seconds=REST, seed=rng)
        assert _hashes(p) == _expected(case)


def test_beta_adds_to_the_old_signal_rather_than_reshuffling_it():
    d = replace(_old_dials("custom_int_seed"), beta_uv=2.0)
    p = simulate_person(d, toy_head(), n_trials=N, rest_seconds=REST, seed=11)
    assert _hashes(p)["y"] == _expected("custom_int_seed")["y"]        # same trial order
    assert _hashes(p)["gain"] == _expected("custom_int_seed")["gain"]  # same electrode gains
    assert _hashes(p)["X"] != _expected("custom_int_seed")["X"]


BETA_ONLY = replace(QUIET, mu_uv=0.0)                   # beta rhythm only: no mu, background or hiss


def test_beta_at_set_frequency_and_strength_at_rest():
    for freq in (17.0, 24.0):
        p = simulate_person(replace(BETA_ONLY, beta_uv=2.0, beta_freq=freq), toy_head(), seed=6)
        f, psd = signal.welch(p["rest"][C3], 250, nperseg=2000)
        assert abs((f * psd).sum() / psd.sum() - freq) < 0.4
        assert abs(p["rest"][C3].std() - 2.0) < 0.2


def test_beta_drop_is_opposite_the_imagined_hand_and_has_its_own_depth():
    d = replace(BETA_ONLY, beta_uv=2.0, beta_erd_depth=0.6, erd_depth=0.0, erd_onset=0.3, erd_ramp=0.2)
    p = simulate_person(d, toy_head(), seed=7)
    late = (p["X"][:, :, 250:] ** 2).mean(axis=-1)
    left, right = p["y"] == 0, p["y"] == 1
    assert abs(late[right, C3].mean() / late[left, C3].mean() - 0.4) < 0.08
    assert abs(late[left, C4].mean() / late[right, C4].mean() - 0.4) < 0.08
    # And the mu drop does not leak into beta: depth 0 for beta means no lateralised beta change.
    q = simulate_person(replace(d, beta_erd_depth=0.0, erd_depth=0.8), toy_head(), seed=7)
    late = (q["X"][:, :, 250:] ** 2).mean(axis=-1)
    assert abs(late[right, C3].mean() / late[left, C3].mean() - 1.0) < 0.1


def test_sampled_beta_dials_stay_in_range_and_linked_depth_follows_mu():
    rng = np.random.default_rng(1)
    for _ in range(100):
        d = sample_dials(rng, with_beta="independent")
        for name, (lo, hi, _) in {**DIAL_RANGES, **BETA_RANGES}.items():
            assert lo <= getattr(d, name) <= hi
        d = sample_dials(rng, with_beta="linked")
        lo, hi = BETA_LINK_FACTOR
        assert lo * d.erd_depth - 1e-12 <= d.beta_erd_depth <= hi * d.erd_depth + 1e-12
    with pytest.raises(ValueError):
        sample_dials(rng, with_beta="yes")
