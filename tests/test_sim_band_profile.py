"""Band-shuffle tool (scripts/sim_band_profile.py) on synthetic arrays."""
import numpy as np

from scripts.sim_band_profile import BANDS, GROUPS, SEGMENTS, Shuffler, conditions, perm_for, shuffle
from scripts.sim_band_ablation import band_mask


def test_within_class_permutation_keeps_labels_and_across_mixes_them():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 50)
    p = perm_for(y, "within", rng)
    assert (y[p] == y).all() and sorted(p) == list(range(100)) and (p != np.arange(100)).any()
    q = perm_for(y, "across", rng)
    assert sorted(q) == list(range(100)) and (y[q] != y).any()


def test_shuffle_preserves_out_of_band_part_and_restricted_versions_touch_only_their_part():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((20, 26, 750))
    y = np.repeat([0, 1], 10)
    sh = Shuffler(conditions("a1"), 750, 250.0, 0.5)      # asserts partition of unity inside
    m = sh.masks["8-13"]
    Z = shuffle(X, y, m, "across", np.random.default_rng(2))
    outside = m == 0                                    # bins wholly outside the band (edges hold both)
    assert np.allclose(np.fft.rfft(Z, axis=-1)[..., outside], np.fft.rfft(X, axis=-1)[..., outside])
    assert not np.allclose(np.fft.rfft(Z, axis=-1)[..., m == 1], np.fft.rfft(X, axis=-1)[..., m == 1])
    ch = sh.ch["frontal"]
    Zf = shuffle(X, y, m, "across", np.random.default_rng(2), chans=ch)
    others = [c for c in range(26) if c not in ch]
    assert np.allclose(Zf[:, others], X[:, others]) and not np.allclose(Zf[:, ch], X[:, ch])
    Ze = shuffle(X, y, m, "across", np.random.default_rng(2), w=sh.w["early"])
    t = 0.5 + np.arange(750) / 250
    assert np.allclose(Ze[..., t > 2.2], X[..., t > 2.2]) and not np.allclose(Ze[..., t < 1.8], X[..., t < 1.8])


def test_band_masks_partition_and_presets():
    f = np.fft.rfftfreq(750, 1 / 250)
    total = sum(band_mask(750, 250.0, *b) for b in BANDS.values())
    assert np.allclose(total, 1.0) and len(f) == len(total)
    a2 = conditions("a2", ["4-8"])
    assert len(a2) == 2 * (len(GROUPS) + len(SEGMENTS))
