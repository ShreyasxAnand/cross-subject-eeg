"""Dreyer2023 loader: on a synthetic recording with Dreyer's channel names, rate and annotations."""
import mne
import numpy as np

from eegproj.channels import CHANNELS
from eegproj.data import PreprocConfig
from scripts.dreyer_test import epochs_from_raw, rule

DREYER = ["Fz", "FCz", "Cz", "CPz", "Pz", "C1", "C3", "C5", "C2", "C4", "C6", "EOG1", "EOG2", "EOG3", "EMGg", "EMGd",
          "F4", "FC2", "FC4", "FC6", "CP2", "CP4", "CP6", "P4", "F3", "FC1", "FC3", "FC5", "CP1", "CP3", "CP5", "P3"]


def _raw():
    sf, n = 512.0, int(512 * 60)
    rng = np.random.default_rng(0)
    data = rng.standard_normal((len(DREYER), n)) * 5e-6                     # volts, as MNE stores EEG
    t = np.arange(n) / sf
    c3 = DREYER.index("C3")
    data[c3] += 50e-6 * np.sin(2 * np.pi * 12 * t)                          # 50 µV at 12 Hz (in the pass band)
    raw = mne.io.RawArray(data, mne.create_info(DREYER, sf, "eeg"), verbose="ERROR")
    onsets = [7.998, 17.998, 30.0, 40.5]
    desc = ["769", "770", "770", "769"]
    raw.set_annotations(mne.Annotations(onsets + [5.0, 9.25], [0.002] * 6, desc + ["768", "781"]))
    return raw


def test_dreyer_epochs_match_openbmi_conventions():
    cfg = PreprocConfig(l_freq=5.0)
    X, y = epochs_from_raw(_raw(), cfg)
    assert X.shape == (4, 26, 750) and X.dtype == np.float32
    assert y.tolist() == [0, 1, 1, 0]                                          # 769 left = 0, 770 right = 1
    c3 = CHANNELS.index("C3")
    amp = X[:, c3].std(axis=1) * np.sqrt(2)                                    # sine amplitude in µV
    assert np.all(np.abs(amp - 50) < 3)
    others = [i for i in range(26) if i != c3]
    assert X[:, others].std() < 10
    raw = _raw()                                                               # window starts 0.5 s after the cue
    raw.load_data()
    marker = np.zeros(raw.n_times)
    a = int(round((7.998 + 0.5) * 512))
    marker[a:a + 512] = 200e-6 * np.sin(2 * np.pi * 20 * np.arange(512) / 512)
    raw._data[DREYER.index("Cz")] += marker
    X2, _ = epochs_from_raw(raw, cfg)
    cz = CHANNELS.index("Cz")
    burst = np.abs(X2[0, cz])
    assert burst[:250].mean() > 5 * burst[300:].mean()                        # the burst fills the first second


def test_rule_on_dreyer_people():
    r = rule(np.array([2.0, 1.5, 3.0, 0.5, 2.5] * 4))
    assert r["verdict"] == "better" and r["n_people"] == 20
    assert rule(np.array([0.2, -0.1, 0.3, 0.0] * 5))["verdict"] == "no detectable difference"
