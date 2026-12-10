"""Read and preprocess raw EEG on the audited sample timeline."""
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
FS, GUARD = 500, 3500
SOS = butter(4, [0.5, 45], fs=FS, btype="bandpass", output="sos")


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def read_signal(rec):
    path = ROOT / "data" / rec.path
    h = loadmat(path, simplify_cells=True, variable_names=["data", "srate", "pnts", "nbchan", "chanlocs"])
    x = h["data"]
    if isinstance(x, str):
        x = np.fromfile(path.with_suffix(".fdt"), dtype="<f4").reshape(19, -1, order="F")
    names = [c["labels"] for c in h["chanlocs"]]
    assert h["srate"] == FS and x.shape == (19, rec.n_samples) and np.isfinite(x).all()
    return path, x, names


def prepare_signal(x, overlap, suspect, photic, *, guard=GUARD):
    n = x.shape[1]
    shared = np.zeros(n, bool)
    prefix = "photo" if photic else "closed"
    a, b = [round(overlap[f"{prefix}_{edge}_seconds"] * FS) for edge in ("start", "end")]
    shared[a:b] = True
    masks = {}
    for kind, group in suspect.groupby("kind"):
        mask = np.zeros(n, bool)
        for r in group.itertuples():
            mask[r.start_sample:r.end_sample] = True
        masks[kind] = mask
    zeros = np.zeros(n, bool)
    for ch in x:
        for a, b in runs(ch == 0):
            if b - a >= FS // 10:
                zeros[a:b] = True
    masks["channel_zero_100ms"] = zeros
    bad = np.logical_or.reduce(list(masks.values()))
    filtered = np.full_like(x, np.nan, dtype=np.float32)
    for a, b in runs(~(bad | shared)):
        if b - a > 2 * guard:
            seg = sosfiltfilt(SOS, x[:, a:b], axis=1)
            filtered[:, a+guard:b-guard] = seg[:, guard:-guard]
    return shared, masks, bad, filtered
