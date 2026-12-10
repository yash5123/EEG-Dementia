"""Measure posterior photic driving and evaluate its incremental value on paired 10/15 Hz recordings."""
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import periodogram
from scipy.special import softmax

from evaluate_frozen_photic import KEY, manifests
from train_bandpower_baseline import BANDS, CLASSES, FS, OUTPUTS, ROOT, checksum, fit_source, verify_raw
from train_source_cnn import build_cache, recalls
from train_spectral_cdan import close_memmap

PROBES = (10, 15, 20, 30)


def spectra(rows):
    with tempfile.TemporaryDirectory() as tmp:
        cache, channels = build_cache(rows, Path(tmp) / "windows.bin")
        try:
            # build_cache stores common-average referenced microvolts divided by 20.
            freqs, psd = periodogram(np.asarray(cache, dtype=float)*20, fs=FS, window="hann", axis=-1)
        finally:
            close_memmap(cache)
    posterior = psd[:, [channels.index("O1"), channels.index("O2")]].mean(axis=1)
    info = rows.copy()
    for hz in PROBES:
        center = np.flatnonzero(freqs == hz).item()
        # Skip the adjacent Hann bins. Reference offsets are +/-1 and +/-1.5 Hz.
        noise = posterior[:, center + np.array([-3, -2, 2, 3])].mean(axis=1)
        info[f"snr_{hz}"] = 10*np.log10(np.maximum(posterior[:, center], 1e-20)/np.maximum(noise, 1e-20))
    bands = {}
    for lo, hi in BANDS:
        bins = (freqs >= lo) & ((freqs <= hi) if hi == 45 else (freqs < hi))
        power = psd[:, :, bins].sum(axis=-1)*(freqs[1]-freqs[0])
        for i, ch in enumerate(channels):
            bands[f"{ch}_{lo}_{hi}"] = np.log(np.maximum(power[:, i], 1e-12))
    return info, pd.DataFrame(bands)


def main():
    rows = manifests().query("layout=='packed' and nominal_hz in [10,15]").reset_index(drop=True)
    hashes = verify_raw(rows)
    info, bands = spectra(rows)
    groups = [*KEY, "nominal_hz"]
    summary = info.groupby(groups)[[f"snr_{hz}" for hz in PROBES]].mean()
    wide = summary.unstack("nominal_hz").dropna()
    drives = pd.DataFrame(index=wide.index)
    contrasts = {}
    for flash, other in [(10, 15), (15, 10)]:
        for probe in [flash, 2*flash]:
            name = f"probe_{probe}_during_{flash}_minus_{other}_db"
            drives[name] = wide[f"snr_{probe}", flash] - wide[f"snr_{probe}", other]
            contrasts[name] = float(drives[name].mean())
    # Each rate contributes equally to the participant's bandpower vector.
    base = pd.concat([rows[groups], bands], axis=1).groupby(groups).mean().groupby(KEY).mean().loc[wide.index]
    people = base.index.to_frame(index=False)
    frames = []
    for arm, features in [("bandpower", base), ("bandpower_and_driving", base.join(drives))]:
        for fold in sorted(people.test_fold.unique()):
            test = people.test_fold.eq(fold)
            train = ~test
            if set(people.loc[train, "diagnosis"]) != set(CLASSES) or set(people.loc[train, "subject"]) & set(people.loc[test, "subject"]):
                raise ValueError("Invalid development cohort")
            mean, scale, coef = fit_source(features.to_numpy()[train], people[train])
            x = (features.to_numpy()[test] - mean)/scale
            prob = softmax(x @ coef[:-1] + coef[-1], axis=1)
            block = people[test].copy()
            block[CLASSES.tolist()] = prob
            frames.append(block.assign(arm=arm, prediction=CLASSES[prob.argmax(axis=1)]))
    predictions = pd.concat(frames, ignore_index=True)
    scores = []
    for arm, group in predictions.groupby("arm"):
        r = recalls(group)
        scores.append(dict(arm=arm, participants=len(group), balanced_accuracy=r.mean(),
                           **{"recall_"+c: r[c] for c in CLASSES}))
    paired = predictions.pivot(index=KEY, columns="arm", values="prediction")
    truth = paired.index.get_level_values("diagnosis")
    delta = paired.bandpower_and_driving.eq(truth).astype(int) - paired.bandpower.eq(truth).astype(int)
    rng = np.random.default_rng(42)
    draws = [rng.choice(v.to_numpy(), (20000, len(v))).mean(axis=1) for _, v in delta.groupby(level="diagnosis")]
    report = dict(complete_pairs=len(wide), mean_paired_snr_contrasts_db=contrasts,
                  balanced_accuracy_gain=float(delta.groupby(level="diagnosis").mean().mean()),
                  stratified_bootstrap_ci95=np.quantile(np.mean(draws,axis=0), [.025,.975]).tolist(),
                  corrected=int(delta.eq(1).sum()), newly_incorrect=int(delta.eq(-1).sum()),
                  bootstrap_seed=42, bootstrap_replicates=20000,
                  window_counts=rows.nominal_hz.value_counts().to_dict(),
                  people_per_rate=rows.groupby("nominal_hz").subject.nunique().to_dict(),
                  raw_sha256=hashes, manifest_sha256=checksum(ROOT/"results/photic_coverage/packed_candidates.csv"))
    out = OUTPUTS/"photic_driving"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    info.to_csv(out/"window_snr.csv", index=False)
    drives.to_csv(out/"participant_contrasts.csv")
    predictions.to_csv(out/"participant_predictions.csv", index=False)
    metrics = pd.DataFrame(scores)
    metrics.to_csv(out/"metrics.csv", index=False)
    (out/"run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(rows)} windows, {len(wide)} participants with both rates")
    print(pd.Series(contrasts).round(3))
    print(metrics.to_string(index=False))
    print(out)


if __name__ == "__main__":
    main()
