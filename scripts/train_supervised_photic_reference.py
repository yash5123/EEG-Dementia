"""Compare resting and supervised photic training on identical held-out packed photic EEG."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from evaluate_frozen_photic import KEY, manifests
from train_bandpower_baseline import (
    BANDS, CLASSES, FILES, OUTPUTS, PHOTO, REST, ROOT, checksum, extract, fit_source, inputs, verify_raw,
)
from train_source_cnn import SEED, matched_rest, recalls


def window_manifest():
    photo = manifests().query("layout=='packed'").drop(columns="layout")
    rest = inputs().query("dataset==@REST")
    pool = pd.concat([rest, photo], ignore_index=True)
    # Match available EEG duration per person across training conditions.
    data = pd.concat([matched_rest(pool), photo], ignore_index=True)
    counts = data.groupby([*KEY, "dataset"]).size().unstack()
    if len(counts) != 73 or not counts[REST].equals(counts[PHOTO]) or counts[PHOTO].sum() != 255:
        raise ValueError("Resting and photic windows are not matched across the frozen cohort")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Run both five-fold reference models")
    args = parser.parse_args()
    data = window_manifest()
    print("Validated 73 participants and 255 two-second windows per condition across five folds.", flush=True)
    if not args.train:
        return
    raw_hashes = verify_raw(data)
    features = pd.DataFrame(extract(data)).groupby([data[k] for k in [*KEY, "dataset"]]).mean()
    photo = features.xs(PHOTO, level="dataset")
    meta = photo.index.to_frame(index=False)
    predictions = []
    for dataset, arm in [(REST, "rest_to_photic"), (PHOTO, "photic_supervised")]:
        source = features.xs(dataset, level="dataset")
        pd.testing.assert_index_equal(source.index, photo.index)
        for fold in sorted(meta.test_fold.unique()):
            test = meta.test_fold.eq(fold)
            train = ~test
            if set(meta.loc[test, "subject"]) & set(meta.loc[train, "subject"]):
                raise ValueError("Participant leakage")
            mean, scale, coef = fit_source(source.to_numpy()[train], meta[train])
            prob = softmax(((photo.to_numpy()[test]-mean)/scale) @ coef[:-1] + coef[-1], axis=1)
            part = meta[test].copy()
            part[CLASSES.tolist()] = prob
            part["prediction"] = CLASSES[prob.argmax(axis=1)]
            predictions.append(part.assign(arm=arm))
    pred = pd.concat(predictions, ignore_index=True)
    metrics = []
    for arm, group in pred.groupby("arm"):
        r = recalls(group)
        metrics.append(dict(arm=arm, participants=len(group), balanced_accuracy=r.mean(),
                            **{"recall_"+c: r[c] for c in CLASSES}))
    paired = pred.pivot(index=KEY, columns="arm", values="prediction")
    truth = paired.index.get_level_values("diagnosis")
    delta = paired.photic_supervised.eq(truth).astype(int) - paired.rest_to_photic.eq(truth).astype(int)
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(group.to_numpy(), size=(20000, len(group))).mean(axis=1)
             for _, group in delta.groupby(level="diagnosis")]
    report = dict(supervised_minus_transfer=delta.groupby(level="diagnosis").mean().mean(),
                  ci95=np.quantile(np.mean(draws, axis=0), [.025, .975]).tolist(),
                  corrected=int(delta.eq(1).sum()), newly_incorrect=int(delta.eq(-1).sum()),
                  bootstrap_replicates=20000, bootstrap_seed=SEED)
    out = OUTPUTS / "supervised_photic_reference" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_full")
    out.mkdir(parents=True)
    data.to_csv(out / "windows.csv", index=False)
    pred.to_csv(out / "participant_predictions.csv", index=False)
    scores = pd.DataFrame(metrics)
    scores.to_csv(out / "metrics.csv", index=False)
    paired.assign(correctness_change=delta).to_csv(out / "participant_changes.csv")
    (out / "paired_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    paths = [*FILES, Path("scripts/train_supervised_photic_reference.py"), Path("scripts/train_source_cnn.py"),
             Path("scripts/evaluate_frozen_photic.py"), Path("results/photic_coverage/packed_candidates.csv")]
    record = dict(bands_hz=BANDS, features="participant mean of 95 channel-wise log-bandpower features",
                  classifier="L2 multinomial logistic regression; unit penalty; training-fold scaling",
                  rest_sampling_seed=SEED, raw_sha256=raw_hashes, file_sha256={str(p): checksum(ROOT/p) for p in paths})
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(scores.to_string(index=False))
    print(json.dumps(report, indent=2))
    print(out)


if __name__ == "__main__":
    main()
