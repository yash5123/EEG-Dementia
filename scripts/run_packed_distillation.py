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
    parser.add_argument("--two-head", action="store_true", help="Compare a hierarchical student with the archived flat packed student")
    args = parser.parse_args()
    packed = manifests().query("layout=='packed'").drop(columns="layout")
    match_key = [*KEY, "start_sample", "end_sample"]
    expected = pd.read_csv(ROOT / "results" / RUNS["paired_distill"] / "matched_windows.csv")
    current = matched_rest(inputs())
    pd.testing.assert_frame_equal(current[match_key].reset_index(drop=True), expected[match_key])
    reference = RUNS["paired_distill"]
    if args.two_head:
        reference = "spectral_paired_distill_matchedval_packed/20261209T112943347875Z_full"
        frozen_path = ROOT / "results" / reference / "participant_predictions.csv"
        frozen = pd.read_csv(frozen_path).query("condition=='photic'")
        saved_windows = pd.read_csv(ROOT / "results" / reference / "window_omissions.csv")
        # Single-window participants have no omission rows, so check their counts below.
        coords = ["subject", "start_sample", "end_sample", "nominal_hz"]
        multiple = packed.groupby("subject").subject.transform("size").gt(1)
        pd.testing.assert_frame_equal(packed.loc[multiple, coords].sort_values(coords).reset_index(drop=True),
                                      saved_windows[coords].sort_values(coords).reset_index(drop=True))
    else:
        frozen_path = ROOT / "results/photic_coverage/frozen_evaluation/participant_predictions.csv"
        frozen = pd.read_csv(frozen_path).query("model=='paired_distill' and layout=='packed'")
    frozen = frozen.set_index(KEY).sort_index()
    pd.testing.assert_series_equal(packed.groupby(KEY).size(), frozen.windows, check_names=False)
    if args.smoke:
        frozen = frozen[frozen.index.get_level_values("test_fold") == 1]
    options = parse_args(["--mode", "paired_distill", "--matched-validation", "--device", args.device,
                          "--smoke" if args.smoke else "--train"])
    out = run_experiment(options, packed_photo=packed, two_head=args.two_head)
    predictions = pd.read_csv(out / "participant_predictions.csv").query("condition=='photic'").set_index(KEY).sort_index()
    pd.testing.assert_series_equal(predictions.windows, frozen.windows)
    before, after = ("flat", "two_head") if args.two_head else ("canonical_training", "packed_training")
    changes = pd.DataFrame({before: frozen.prediction, after: predictions.prediction})
    truth = changes.index.get_level_values("diagnosis")
    delta = changes[after].eq(truth).astype(int) - changes[before].eq(truth).astype(int)
    changes.assign(correctness_change=delta).to_csv(out / "participant_changes.csv")
    rng = np.random.default_rng(42)
    draws = [rng.choice(group.to_numpy(), size=(20000, len(group))).mean(axis=1)
             for _, group in delta.groupby(level="diagnosis")]
    baseline = recalls(frozen.reset_index())
    new = recalls(predictions.reset_index())
    report = dict(reference_run=reference, evaluation_layout="packed",
                  smoke=args.smoke, participants=len(delta), windows=int(predictions.windows.sum()),
                  reference_balanced_accuracy=baseline.mean(), retrained_balanced_accuracy=new.mean(),
                  balanced_accuracy_difference=(new-baseline).mean(), recall_differences=(new-baseline).to_dict(),
                  corrected=int(delta.eq(1).sum()), newly_incorrect=int(delta.eq(-1).sum()),
                  bootstrap_replicates=20000, bootstrap_seed=42,
                  paired_stratified_ci95=np.quantile(np.mean(draws, axis=0), [.025, .975]).tolist())
    if args.two_head:
        for name in (before, after):
            actual_patient = truth != "HC"
            predicted_patient = changes[name].ne("HC")
            report[name + "_errors"] = dict(
                patients_called_healthy=int((actual_patient & ~predicted_patient).sum()),
                healthy_called_patient=int((~actual_patient & predicted_patient).sum()),
                subtype_confusions=int((actual_patient & predicted_patient & changes[name].ne(truth)).sum()))
    (out / "packed_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
