"""Evaluate the frozen DGX checkpoints on canonical and repacked photic windows."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from train_spectral_cdan import (
    CLASSES, PHOTO, ROOT, build_cache, close_memmap, inputs, make_dual_model,
    predict_models, recalls, verify_raw,
)

RUNS = {
    "source_only": "spectral_source_only_matchedval/20261209T111329714676Z_full",
    "paired_distill": "spectral_paired_distill_matchedval/20261209T111538698426Z_full",
}
KEY = ["subject", "diagnosis", "test_fold"]


def manifests():
    original = inputs().query("dataset == @PHOTO").copy()
    people = original[KEY].drop_duplicates()
    local = ROOT / "baseline_inputs/packed_candidates.csv"
    candidates = pd.read_csv(local if local.is_file() else ROOT / "results/photic_coverage/packed_candidates.csv")
    packed = candidates.merge(people, on="subject", validate="many_to_one").sort_values(["subject", "start_sample"])
    for _, group in packed.groupby("subject"):
        if (group.start_sample.to_numpy()[1:] < group.end_sample.to_numpy()[:-1]).any():
            raise ValueError("Overlapping packed windows")
    if (len(original), len(packed), len(people)) != (221, 255, 73) or set(packed.subject) != set(people.subject):
        raise ValueError("Unexpected frozen cohort or manifest")
    if not (packed.end_sample - packed.start_sample).eq(1000).all():
        raise ValueError("Expected two-second windows")
    return pd.concat([original.assign(layout="canonical"), packed.assign(layout="packed", dataset=PHOTO)],
                     ignore_index=True)


def evaluate(mode, directory, data, cache, channels, device):
    import torch

    record = json.loads((directory / "run.json").read_text())
    if (record["channels"] != channels or record["classes"] != CLASSES.tolist()
            or record["alignment_mode"] != mode or record["refit_seeds"] != 3):
        raise ValueError(f"Incompatible checkpoint metadata in {directory}")
    frames = []
    for fold, rows in data.groupby("test_fold"):
        bundle = torch.load(directory / f"fold_{fold}.pt", map_location="cpu", weights_only=True)
        if set(bundle) != {"seed_0", "seed_1", "seed_2"}:
            raise ValueError(f"Unexpected seeds for fold {fold}")
        models = []
        for name in sorted(bundle):
            model = make_dual_model(torch, mode=mode)
            model.load_state_dict(bundle[name])
            models.append(model.to(device))
        for layout, subset in rows.groupby("layout"):
            pred, _ = predict_models(torch, models, cache, subset, device)
            frames.append(pred.assign(layout=layout, model=mode))
    predictions = pd.concat(frames, ignore_index=True)
    canonical = predictions.query("layout=='canonical'").set_index(KEY).sort_index()
    saved = pd.read_csv(directory / "participant_predictions.csv").query("condition=='photic'").set_index(KEY).sort_index()
    pd.testing.assert_index_equal(canonical.index, saved.index)
    pd.testing.assert_frame_equal(canonical[["prediction", "windows"]], saved[["prediction", "windows"]])
    max_difference = np.abs(canonical[CLASSES] - saved[CLASSES]).to_numpy().max()
    print(f"{mode}: maximum canonical probability difference vs DGX = {max_difference:.7f}")
    np.testing.assert_allclose(canonical[CLASSES], saved[CLASSES], atol=0.001, rtol=0)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/frozen_photic_coverage")
    args = parser.parse_args()
    data = manifests()
    verify_raw(data)
    with tempfile.TemporaryDirectory() as tmp:
        cache, channels = build_cache(data, Path(tmp) / "windows.bin")
        try:
            predictions = pd.concat([evaluate(mode, ROOT / "results" / run, data, cache, channels, args.device)
                                     for mode, run in RUNS.items()], ignore_index=True)
        finally:
            close_memmap(cache)
    metrics, comparisons = [], []
    for (mode, layout), rows in predictions.groupby(["model", "layout"]):
        r = recalls(rows)
        metrics.append(dict(model=mode, layout=layout, participants=len(rows), windows=rows.windows.sum(),
                            balanced_accuracy=r.mean(), **{"recall_"+c: r[c] for c in CLASSES}))
    for mode, rows in predictions.groupby("model"):
        correct = rows.assign(correct=rows.prediction.eq(rows.diagnosis).astype(int)).pivot(
            index=KEY, columns="layout", values="correct")
        delta = correct.packed - correct.canonical
        rng = np.random.default_rng(42)
        draws = [rng.choice(group.to_numpy(), size=(20000, len(group))).mean(axis=1)
                 for _, group in delta.groupby(level="diagnosis")]
        low, high = np.quantile(np.mean(draws, axis=0), [.025, .975])
        comparisons.append(dict(model=mode, corrected=(delta==1).sum(), newly_incorrect=(delta==-1).sum(),
                                packed_minus_canonical=delta.groupby(level="diagnosis").mean().mean(),
                                ci95_low=low, ci95_high=high))
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for name, frame in (("participant_predictions", predictions), ("metrics", pd.DataFrame(metrics)),
                        ("paired_differences", pd.DataFrame(comparisons))):
        frame.to_csv(args.output_dir / f"{name}.csv", index=False)
        if name != "participant_predictions":
            print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
