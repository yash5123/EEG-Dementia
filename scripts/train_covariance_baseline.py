"""Source-only participant-level tangent-space EEG covariance baseline."""
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from train_bandpower_baseline import fit_source
from train_spectral_cdan import (CLASSES, FILES, FS, N_TIME, OUTPUTS, PHOTO, REST, ROOT,
                                 build_cache, checksum, close_memmap, inputs, matched_rest, recalls, verify_raw)

BANDS = [(2, 4), (4, 8), (8, 13), (13, 30)]
SHRINKAGE = 0.1


def matrix_function(x, transform):
    eig, vec = np.linalg.eigh(x)
    return (vec * transform(eig)[..., None, :]) @ vec.swapaxes(-1, -2)


def covariance(cache, rows):
    total = np.zeros((len(BANDS), 19, 19))
    freq = np.fft.rfftfreq(N_TIME, 1 / FS)
    taper = np.hanning(N_TIME)
    for start in range(0, len(rows), 64):
        x = cache[rows.index[start:start+64]].astype(float)
        spectrum = np.fft.rfft((x-x.mean(axis=-1, keepdims=True))*taper, axis=-1)
        for i, (low, high) in enumerate(BANDS):
            z = spectrum[:, :, (freq >= low) & (freq < high)]
            cov = (z @ z.conj().swapaxes(1, 2)).real
            trace = np.trace(cov, axis1=1, axis2=2)
            if np.any(trace <= 0):
                raise ValueError("Zero band energy in an eligible window")
            total[i] += (cov / trace[:, None, None]).sum(axis=0)
    return (1-SHRINKAGE)*total/len(rows) + SHRINKAGE*np.eye(19)/19


def features(covs, whitening):
    tangent = matrix_function(whitening @ covs @ whitening, np.log)
    i, j = np.triu_indices(19)
    return (tangent[..., i, j]*np.where(i == j, 1, np.sqrt(2))).reshape(len(covs), -1)


def main():
    data = inputs()
    hashes = verify_raw(data)
    out = OUTPUTS / "covariance_source_only" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_full")
    out.mkdir(parents=True)
    matched = matched_rest(data)
    frames = []
    matrices = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache, channels = build_cache(data, Path(tmp)/"windows.bin")
        try:
            for condition, subset in (("eyes_closed", data[data.dataset.eq(REST)]),
                                      ("eyes_closed_matched", matched), ("photic", data[data.dataset.eq(PHOTO)])):
                for subject, rows in subset.groupby("subject"):
                    matrices.append(covariance(cache, rows))
                    frames.append(dict(subject=subject, condition=condition, test_fold=rows.test_fold.iloc[0],
                                       diagnosis=rows.diagnosis.iloc[0], windows=len(rows)))
        finally:
            close_memmap(cache)
    frame = pd.DataFrame(frames)
    covs = np.stack(matrices)
    for fold in sorted(frame.test_fold.unique()):
        train = frame.condition.eq("eyes_closed") & frame.test_fold.ne(fold)
        test = frame.test_fold.eq(fold)
        # Inverse square root of the training participants' log-Euclidean mean.
        whitening = matrix_function(matrix_function(covs[train], np.log).mean(axis=0), lambda x: np.exp(-x/2))
        mean, scale, coef = fit_source(features(covs[train], whitening), frame[train])
        x = features(covs[test], whitening)
        prob = softmax(((x-mean)/scale) @ coef[:-1] + coef[-1], axis=1)
        frame.loc[test, CLASSES.tolist()] = prob
        np.savez_compressed(out / f"fold_{fold}.npz", whitening=whitening, mean=mean, scale=scale, coef=coef)
    frame["prediction"] = CLASSES[frame[CLASSES.tolist()].to_numpy().argmax(axis=1)]
    metrics = []
    for condition, group in frame.groupby("condition"):
        r = recalls(group)
        metrics.append(dict(condition=condition, participants=len(group), balanced_accuracy=r.mean(),
                            **{"recall_"+c: r[c] for c in CLASSES}))
    frame.to_csv(out / "participant_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    record = dict(bands=BANDS, shrinkage=SHRINKAGE, channels=channels, classes=CLASSES.tolist(),
                  raw_sha256=hashes, file_sha256={str(p): checksum(ROOT/p) for p in [*FILES,
                  Path("scripts/train_covariance_baseline.py"), Path("scripts/train_source_cnn.py"),
                  Path("scripts/train_spectral_cdan.py")]})
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(out)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
