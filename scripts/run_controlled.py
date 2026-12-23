"""Run the controlled comparisons without requiring any archived prediction files."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import pandas as pd

import train_controlled_da as main_models
import train_da_ablations as ablations
import train_controlled_distillation as distillation
from evaluate_reverse_transfer import COORD, KEY, require
from train_bandpower_baseline import ROOT, PHOTO, REST, inputs, checksum
from train_supervised_photic_reference import window_manifest


def inventory():
    """Build the original index order. Train only on the rows selected by each trainer."""
    frozen = window_manifest()
    photo = frozen[frozen.dataset == PHOTO]
    rest = inputs().query("dataset == @REST")
    data = pd.concat([photo, rest], ignore_index=True)[
        ["subject","diagnosis","dataset","start_sample","end_sample","nominal_hz","test_fold"]]
    require(len(rest) == 24829 and len(photo) == 255, "Unexpected EEG counts")
    ids = pd.MultiIndex.from_frame(data[COORD])
    require(ids.is_unique, "Duplicate EEG window")
    data["matched"] = ids.isin(pd.MultiIndex.from_frame(frozen[frozen.dataset == REST][COORD]))
    require(data.matched.sum() == 255, "Matched exposure mismatch")
    roster = pd.read_csv(ROOT/"baseline_inputs/participant_folds.csv")[KEY].sort_values("subject")
    require(roster.subject.nunique() == len(roster) == 73, "Cohort mismatch")
    for part in (photo, rest, data[data.matched]):
        pd.testing.assert_frame_equal(part[KEY].drop_duplicates().sort_values("subject").reset_index(drop=True),
                                      roster.reset_index(drop=True))
    for fold in main_models.FOLDS:
        main_models.split(data, fold)
    digest = sha256(data.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    require(digest == "314acca645f6dc956b9a6753e77c945f1473c2e32dcdf4eda0a212f8c4b9e642",
            "Controlled window order, labels, matching or fold assignments changed")
    return data, roster, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["baseline", "ablations", "distillation", "overlap"])
    parser.add_argument("--reference", type=Path, help="Completed baseline run directory for follow-up stages")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if (args.stage == "baseline") != (args.reference is None):
        parser.error("Each stage after baseline requires --reference pointing to the full baseline run.")
    # Keep the archived trainer source hashes intact. Supply regenerated manifests
    # and the caller's run directory in this one-shot process.
    import train_controlled_da_overlap_excluded as overlap
    module = {"baseline":main_models, "ablations":ablations, "distillation":distillation,
              "overlap":overlap}[args.stage]
    module.inventory = inventory
    if args.reference:
        ablations.REFERENCE = distillation.REFERENCE = overlap.ORIG_DIR = args.reference.resolve()
    integrity = pd.read_csv(ROOT/"baseline_inputs/input_integrity.csv")
    for row in integrity.itertuples():
        require(checksum(ROOT/"data"/row.path) == row.sha256_after, "Local input changed after preparation")
    sys.argv = [sys.argv[0], "--device", args.device]
    if args.train:
        sys.argv.append("--train")
    if args.smoke:
        sys.argv.append("--smoke")
    module.main()


if __name__ == "__main__":
    main()
