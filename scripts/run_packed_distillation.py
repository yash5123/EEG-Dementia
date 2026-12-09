"""Retrain paired distillation with packed development windows and compare on packed test windows."""
import argparse
import json

import numpy as np
import pandas as pd

from evaluate_frozen_photic import KEY, RUNS, manifests
from train_spectral_cdan import CLASSES, ROOT, inputs, matched_rest, parse_args, recalls, run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--train", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    packed = manifests().query("layout=='packed'").drop(columns="layout")
    match_key = [*KEY, "start_sample", "end_sample"]
    expected = pd.read_csv(ROOT / "results" / RUNS["paired_distill"] / "matched_windows.csv")
    current = matched_rest(inputs())
    pd.testing.assert_frame_equal(current[match_key].reset_index(drop=True), expected[match_key])
    frozen_path = ROOT / "results/photic_coverage/frozen_evaluation/participant_predictions.csv"
    frozen = pd.read_csv(frozen_path).query("model=='paired_distill' and layout=='packed'").set_index(KEY).sort_index()
    pd.testing.assert_series_equal(packed.groupby(KEY).size(), frozen.windows, check_names=False)
    if args.smoke:
        frozen = frozen[frozen.index.get_level_values("test_fold") == 1]
    options = parse_args(["--mode", "paired_distill", "--matched-validation", "--device", args.device,
                          "--smoke" if args.smoke else "--train"])
    out = run_experiment(options, packed_photo=packed)
    predictions = pd.read_csv(out / "participant_predictions.csv").query("condition=='photic'").set_index(KEY).sort_index()
    pd.testing.assert_series_equal(predictions.windows, frozen.windows)
    changes = pd.DataFrame({"canonical_training": frozen.prediction, "packed_training": predictions.prediction})
    truth = changes.index.get_level_values("diagnosis")
    delta = changes.packed_training.eq(truth).astype(int) - changes.canonical_training.eq(truth).astype(int)
    changes.assign(correctness_change=delta).to_csv(out / "participant_changes.csv")
    rng = np.random.default_rng(42)
    draws = [rng.choice(group.to_numpy(), size=(20000, len(group))).mean(axis=1)
             for _, group in delta.groupby(level="diagnosis")]
    baseline = recalls(frozen.reset_index())
    new = recalls(predictions.reset_index())
    report = dict(reference_run=RUNS["paired_distill"], evaluation_layout="packed",
                  smoke=args.smoke, participants=len(delta), windows=int(predictions.windows.sum()),
                  reference_balanced_accuracy=baseline.mean(), retrained_balanced_accuracy=new.mean(),
                  balanced_accuracy_difference=(new-baseline).mean(), recall_differences=(new-baseline).to_dict(),
                  corrected=int(delta.eq(1).sum()), newly_incorrect=int(delta.eq(-1).sum()),
                  bootstrap_replicates=20000, bootstrap_seed=42,
                  paired_stratified_ci95=np.quantile(np.mean(draws, axis=0), [.025, .975]).tolist())
    (out / "packed_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
