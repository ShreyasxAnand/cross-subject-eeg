"""Channel set shared by OpenBMI (Lee2019_MI) and Dreyer2023.

The guide fixes the channel set as the overlap of the two datasets, because the
simulator's head model and the second-dataset test both depend on it.
Dreyer2023 has 27 EEG channels; OpenBMI has every one except FCz, so the
overlap is 26 channels, all over the motor strip.

`scripts/data_check_channels.py` recomputes this from MOABB metadata.
"""

CHANNELS = [
    "Fz", "F3", "F4",
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "P3", "Pz", "P4",
]

assert len(CHANNELS) == 26

# Left-right mirror of the cap : each left electrode with its right twin;
# the four midline electrodes stay.
MIRROR_PAIRS = [("F3", "F4"), ("FC5", "FC6"), ("FC3", "FC4"), ("FC1", "FC2"), ("C5", "C6"), ("C3", "C4"),
                ("C1", "C2"), ("CP5", "CP6"), ("CP3", "CP4"), ("CP1", "CP2"), ("P3", "P4")]
MIDLINE = ["Fz", "Cz", "CPz", "Pz"]


def mirror_index(channels=None) -> list[int]:
    """m with m[i] = index of channel i's mirror twin (itself on the midline). x[:, m] is the mirrored trial."""
    channels = CHANNELS if channels is None else list(channels)
    twin = {a: b for a, b in MIRROR_PAIRS} | {b: a for a, b in MIRROR_PAIRS} | {c: c for c in MIDLINE}
    missing = [c for c in channels if c not in twin]
    if missing:
        raise ValueError(f"no mirror twin defined for {missing}")
    m = [channels.index(twin[c]) for c in channels]
    assert sorted(m) == list(range(len(channels))) and all(m[m[i]] == i for i in range(len(m)))
    return m
