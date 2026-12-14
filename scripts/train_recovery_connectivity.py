"""Connectivity CDAN on the two frozen 1.6 s manifests for 73 paired participants."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
import torch

from train_connectivity_cdan import (
    CLEAN_BAND_EDGES_HZ,
    HARMONICS_HZ,
    MAX_EPOCHS,
    SRC_PER_PERSON,
    TGT_PER_PERSON,
    fit_fold,
    harmonic_notch_mask,
)
from train_recovery_emg import (
    ARMS,
    CLASSES,
    FS,
    FoldCache,
    PHOTO,
    REFERENCE,
    REST,
    ROOT,
    SAMPLES,
    TABLES,
    check,
    paired_bootstrap_delta,
    recalls,
    run_recovery,
)

EMG = ROOT / "results/recovery_emg_1600ms/20261214T052450206390Z_full"
CDAN = ROOT / "results/connectivity_cdan/20261209T083042930912Z_full"
REFERENCES = {
    "connectivity_2s": (CDAN, "794aa751ced9c626b071b80c7ab4900b257894ab3d2c19fd69647eba10009a31"),
    "emg_strict": (EMG / "strict", "c5ae801650101dbb033d59f2ae8bda596a3205c7a248d5dce2a33dd8a10d704b"),
    "emg_standard": (EMG / "standard", "c65d444218c45377c9d86633473dcce3d5b529f616c7922c5cb144153f323474"),
    "emg_2s": (REFERENCE, "e94b8a3ad82bd4b5e072f7e60cba44f72d77fc9eaa182f0b541158b9eae33e5c"),
}
SETTINGS = dict(
    mode="cdan",
    balanced=True,
    domain_weight=0.5,
    coral_weight=50.0,
    im_weight=0.08,
    lr=5e-4,
    horizon_epochs=MAX_EPOCHS,
    src_per_person=SRC_PER_PERSON,
    tgt_per_person=TGT_PER_PERSON,
    alpha_sim_prob=0.5,
)
PRIMARY = "photic_equal_rate"


def check_masks():
    freqs, mask = harmonic_notch_mask(torch, n_time=SAMPLES)
    for hz in HARMONICS_HZ:
        center = round(hz * SAMPLES / FS)
        check(
            freqs[center].item() == hz and mask[center - 1 : center + 2].sum().item() == 0,
            "Invalid harmonic rejection",
        )
    check((mask == 0).sum().item() == 3 * len(HARMONICS_HZ), "Unexpected notch width")


def fit(cache, parts, device, seed, epochs, smoke):
    src, tgt, val = parts
    check(cache.shape[1:] == (19, SAMPLES), "Invalid EEG dimensions")
    check(
        src.dataset.eq(REST).all()
        and tgt.dataset.eq(PHOTO).all()
        and "diagnosis" not in tgt
        and set(src.subject) == set(tgt.subject),
        "Invalid adaptation data",
    )
    check(not src.index.intersection(tgt.index).size, "Shared row IDs")
    if val is not None:
        check(
            val.dataset.eq(REST).all()
            and set(val.subject).isdisjoint(src.subject)
            and val.index.intersection(src.index.union(tgt.index)).empty,
            "Validation leakage",
        )
    labels = np.full(len(cache), -1, dtype=np.int64)
    labels[src.index] = pd.Categorical(src.diagnosis, categories=CLASSES).codes
    training = FoldCache(cache, src, tgt, None)
    validation = FoldCache(cache, None, None, val) if val is not None else None
    check(
        (labels[src.index] >= 0).all()
        and (labels[tgt.index] == -1).all()
        and np.count_nonzero(labels != -1) == len(src),
        "Label mask error",
    )
    return fit_fold(
        torch,
        training,
        src,
        tgt,
        val,
        labels,
        epochs,
        device,
        seed,
        validation_cache=validation,
        **SETTINGS,
    )


def metadata(smoke):
    return dict(
        primary="Strict CDAN versus Strict EMG, photic_equal_rate",
        sensitivity="Standard, uniform-window pooling, resting and historical comparisons",
        model="Connectivity CDAN",
        extra_rest_subjects=[],
        training=SETTINGS,
        optimizer="AdamW",
        scheduler="cosine per fit, minimum LR 0.00005",
        label_smoothing=0.05,
        connectivity_dropout=0.30,
        refit_seeds=1 if smoke else 3,
        harmonics_masked_hz=HARMONICS_HZ,
        notch_half_width_hz=FS / SAMPLES,
        spectral_bands=CLEAN_BAND_EDGES_HZ,
        alpha_attenuation_band_hz=[7.5, 13.0],
        references_lf_sha256={
            (path / "participant_predictions.csv").relative_to(ROOT).as_posix(): h
            for path, h in REFERENCES.values()
        },
    )


def verify_references():
    for key, (path, h) in REFERENCES.items():
        file = path / "participant_predictions.csv"
        check(
            sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == h, "Changed reference " + key
        )


def compare(out, predictions, smoke):
    # Parse historical predictions only after both arms have finished.
    verify_references()
    frames = dict(predictions)
    for key, (path, _) in REFERENCES.items():
        frames[key] = pd.read_csv(path / "participant_predictions.csv")
    folds = pd.read_csv(TABLES / "participant_folds.csv")
    if smoke:
        folds = folds[folds.test_fold == 1]
    expected = folds.set_index("subject").sort_index()

    def select(name, condition):
        rows = frames[name]
        rows = rows[rows.condition.eq(condition)].sort_values("subject")
        if smoke:
            rows = rows[rows.test_fold == 1]
        check(
            rows.set_index("subject")[["diagnosis", "test_fold"]].equals(
                expected[["diagnosis", "test_fold"]]
            ),
            "Unpaired subjects, diagnosis or folds: " + name,
        )
        check(
            rows[CLASSES].idxmax(axis=1).eq(rows.prediction).all()
            and np.allclose(rows[CLASSES].sum(axis=1), 1, rtol=0, atol=1e-6),
            "Invalid probabilities",
        )
        return rows

    stats = {}
    for condition in [PRIMARY, "photic", "eyes_closed", "eyes_closed_matched"]:
        pairs = [("strict", "standard")]
        for arm in ARMS:
            pairs.extend([(arm, "emg_" + arm), (arm, "emg_2s")])
            if condition != PRIMARY:
                pairs.append((arm, "connectivity_2s"))
        for left, right in pairs:
            a, b = select(left, condition), select(right, condition)
            result = paired_bootstrap_delta(a, b)
            result.update(
                balanced_accuracy=float(recalls(a).mean()),
                reference_accuracy=float(recalls(b).mean()),
                recall_change=(recalls(a) - recalls(b)).to_dict(),
            )
            stats[f"{condition}_{left}_minus_{right}"] = result
    transitions = folds.set_index("subject").sort_index()
    for name in ("emg_2s", "emg_standard", "strict", "standard"):
        transitions[name] = select(name, PRIMARY).set_index("subject").prediction
    truth = transitions.diagnosis
    missed = transitions.emg_2s.ne(truth) & transitions.emg_standard.ne(truth)
    check(smoke or missed.sum() == 17, "Unexpected historical error set")
    transitions["both_emg_incorrect"] = missed
    for arm in ARMS:
        recovered = missed & transitions[arm].eq(truth)
        transitions[arm + "_recovered"] = recovered
        stats[arm + "_shared_errors"] = dict(
            total=int(missed.sum()),
            recovered=int(recovered.sum()),
            by_class=recovered.groupby(truth).sum().astype(int).to_dict(),
        )
        if not smoke:
            change = stats[f"{PRIMARY}_{arm}_minus_emg_{arm}"]
            print(
                f"{arm} vs matched EMG: {100*change['balanced_accuracy_gain']:+.2f} pp. "
                f"Recovered {recovered.sum()}/{missed.sum()} shared EMG errors.",
                flush=True,
            )
    transitions.to_csv(out / "participant_changes.csv")
    (out / "comparisons.json").write_text(json.dumps(stats, indent=2))


def main():
    check_masks()
    verify_references()
    run_recovery(
        description=__doc__,
        directory="recovery_connectivity_cdan_1600ms",
        fit_fn=fit,
        max_epochs=MAX_EPOCHS,
        compare=compare,
        metadata=metadata,
        scripts=("train_recovery_connectivity", "train_connectivity_cdan"),
    )


if __name__ == "__main__":
    main()
