"""Run the prespecified paired-distillation experiment on the frozen 73-person cohort."""
import argparse
import json

import numpy as np
import pandas as pd

from train_spectral_cdan import CLASSES, parse_args, run_experiment


def compare(control_dir, paired_dir):
    keys = ["subject", "test_fold", "diagnosis"]

    def photic(path):
        df = pd.read_csv(path / "participant_predictions.csv").query("condition=='photic'")
        return df.set_index(keys, verify_integrity=True).sort_index()

    control, paired = photic(control_dir), photic(paired_dir)
    pd.testing.assert_series_equal(control.windows, paired.windows)
    truth = paired.index.get_level_values("diagnosis")
    gains = paired.prediction.eq(truth).astype(int) - control.prediction.eq(truth).astype(int)
    rng = np.random.default_rng(42)
    draws = []
    by_class = {}
    for diagnosis in CLASSES:
        values = gains[truth == diagnosis].to_numpy()
        by_class[str(diagnosis)] = float(values.mean())
        draws.append(rng.choice(values, size=(20000, len(values))).mean(axis=1))
    report = dict(control_run=control_dir.name, paired_run=paired_dir.name, condition="photic",
                  participants=len(gains), recall_differences=by_class,
                  balanced_accuracy_difference=float(np.mean(list(by_class.values()))),
                  participant_stratified_percentile_ci95=np.quantile(np.mean(draws, axis=0), [.025,.975]).tolist(),
                  bootstrap_replicates=20000, bootstrap_seed=42)
    (paired_dir / "paired_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--train", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    common = ["--matched-validation", "--device", args.device, "--smoke" if args.smoke else "--train"]
    source = run_experiment(parse_args([*common, "--mode", "source_only"]))
    paired = run_experiment(parse_args([*common, "--mode", "paired_distill"]))
    compare(source, paired)
