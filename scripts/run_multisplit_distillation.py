"""Retrain 62.87% paired-distillation model across multiple independent diagnosis-stratified 5-fold splits."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_equal_rate_photic import aggregate_windows
from evaluate_frozen_photic import KEY, manifests
from train_bandpower_baseline import CLASSES, FILES, OUTPUTS, PHOTO, REST, ROOT, TABLES, checksum, verify_raw
from train_dann import adaptation_rows
from train_source_cnn import SEED, build_cache, inputs, matched_rest, recalls
from train_spectral_cdan import (
    BAND_EDGES_HZ, MAX_EPOCHS, close_memmap, fit_fold, predict_models, smooth_scores,
)

RESULTS = ROOT / "results"


def build_stratified_fold_map(subjects_df: pd.DataFrame, split_seed: int) -> dict:
    """Create a diagnosis-stratified 5-fold mapping matching canonical class counts per fold."""
    rng = np.random.default_rng(split_seed)
    fold_map = {}
    for cls in CLASSES:
        sub = subjects_df[subjects_df["diagnosis"] == cls]
        sids = np.array(sorted(sub["subject"].tolist()), dtype=object)
        target_folds = np.array(sub["test_fold"].tolist(), dtype=int)
        rng.shuffle(sids)
        for sid, fold_id in zip(sids, target_folds):
            fold_map[str(sid)] = int(fold_id)
    return fold_map


def validate_all_inner_splits(all_data: pd.DataFrame, photo: pd.DataFrame, paired_subjects: set):
    """Verify strict participant disjointness across all 5 outer folds and 20 inner splits."""
    for outer in range(1, 6):
        dev = all_data[all_data.test_fold.ne(outer) & all_data.dataset.eq(REST)]
        test = all_data[all_data.test_fold.eq(outer)]
        assert set(dev.subject).isdisjoint(test.subject)
        for inner in [f for f in range(1, 6) if f != outer]:
            val = dev[dev.test_fold.eq(inner)]
            train = dev[dev.test_fold.ne(inner)]
            adapt = adaptation_rows(photo, train[train.subject.isin(paired_subjects)])
            if adapt.test_fold.isin([inner, outer]).any() or set(train.subject).intersection(val.subject):
                raise ValueError(f"Participant leakage detected at outer={outer}, inner={inner}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--train", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--splits", type=int, default=10, help="Number of fresh stratified splits (1..splits)")
    parser.add_argument("--include-canonical", action="store_true", help="Also run split 0 (canonical archived fold map)")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the active Python environment")

    packed = manifests().query("layout=='packed'").drop(columns="layout")
    base_data = inputs()
    # Keep canonical matched resting subset fixed so only participant fold assignments vary across splits.
    matched_base = matched_rest(base_data)
    all_data_base = pd.concat([base_data, packed], ignore_index=True)
    paired_subjects = set(base_data["subject"].unique())
    subj_meta = base_data[["subject", "diagnosis", "test_fold"]].drop_duplicates("subject").sort_values("subject").reset_index(drop=True)
    assert len(subj_meta) == 73

    split_specs = []
    if args.include_canonical and not args.smoke:
        canon_map = subj_meta.set_index("subject")["test_fold"].to_dict()
        split_specs.append((0, SEED, canon_map))
    n_splits = 1 if args.smoke else args.splits
    for s in range(1, n_splits + 1):
        s_seed = 1000 + s * 37
        split_specs.append((s, s_seed, build_stratified_fold_map(subj_meta, s_seed)))

    # Validate fold balance and inner-split disjointness for every split upfront
    canon_counts = subj_meta.groupby(["test_fold", "diagnosis"]).size()
    assign_rows = []
    for split_id, s_seed, fmap in split_specs:
        tmp_df = subj_meta.copy()
        tmp_df["test_fold"] = tmp_df["subject"].map(fmap)
        cur_counts = tmp_df.groupby(["test_fold", "diagnosis"]).size()
        pd.testing.assert_series_equal(cur_counts, canon_counts)
        tmp_all = all_data_base.copy()
        tmp_all["test_fold"] = tmp_all["subject"].map(fmap)
        tmp_photo = tmp_all.iloc[len(base_data):]
        validate_all_inner_splits(tmp_all, tmp_photo, paired_subjects)
        for r in tmp_df.itertuples():
            assign_rows.append(dict(split_id=split_id, split_seed=s_seed, subject=r.subject, diagnosis=r.diagnosis, test_fold=int(r.test_fold)))

    print(
        f"Validated {len(split_specs)} diagnosis-stratified 5-fold split(s) across 73 paired participants "
        f"({len(packed)} packed photic, {len(matched_base)} matched rest windows).",
        flush=True,
    )

    start = time.perf_counter()
    epochs = 1 if args.smoke else args.max_epochs
    folds = [1] if args.smoke else list(range(1, 6))
    n_seeds = 1 if args.smoke else args.seeds
    mode_tag = "smoke" if args.smoke else "full"
    out = OUTPUTS / "multisplit_paired_distill" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + mode_tag)
    out.mkdir(parents=True)
    print(out, flush=True)

    raw_hashes = verify_raw(all_data_base)
    labels = pd.Categorical(all_data_base.diagnosis, categories=CLASSES).codes.astype("int64")
    labels[all_data_base.dataset.eq(PHOTO).to_numpy()] = -1

    split_metric_rows = []
    fold_metric_rows = []
    all_pred_rows = []

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        # Build canonical CAR waveform memmap once across all splits
        cache, channels = build_cache(all_data_base, Path(tmp) / "windows.bin")
        try:
            for split_id, s_seed, fmap in split_specs:
                split_start = time.perf_counter()
                all_data = all_data_base.copy()
                all_data["test_fold"] = all_data["subject"].map(fmap)
                photo = all_data.iloc[len(base_data):]
                matched = matched_base.copy()
                matched["test_fold"] = matched["subject"].map(fmap)

                predictions = []
                for outer in folds:
                    dev = all_data[all_data.test_fold.ne(outer) & all_data.dataset.eq(REST)]
                    scores = []
                    inner_folds = [f for f in range(1, 6) if f != outer]
                    for inner in inner_folds[:1] if args.smoke else inner_folds:
                        val = matched[matched.test_fold.eq(inner)]
                        train = dev[dev.test_fold.ne(inner)]
                        tgt = adaptation_rows(photo, train[train.subject.isin(paired_subjects)])
                        _, hist = fit_fold(
                            torch, cache, train, tgt, val, labels, epochs, device,
                            SEED + outer * 10 + int(inner),
                            mode="paired_distill",
                            teacher_epochs=1 if args.smoke else 8,
                            lr=args.lr,
                            horizon_epochs=args.max_epochs,
                        )
                        scores.append([r["balanced_accuracy"] for r in hist])

                    chosen = int(smooth_scores(scores).argmax()) + 1
                    dev_tgt = adaptation_rows(photo, dev[dev.subject.isin(paired_subjects)])
                    seed_models = []
                    for s_idx in range(n_seeds):
                        m, _ = fit_fold(
                            torch, cache, dev, dev_tgt, None, labels, chosen, device,
                            SEED + outer * 100 + s_idx,
                            mode="paired_distill",
                            teacher_epochs=1 if args.smoke else 8,
                            lr=args.lr,
                            horizon_epochs=args.max_epochs,
                        )
                        seed_models.append(m)

                    test = all_data[all_data.test_fold.eq(outer)]
                    conditions = {
                        "eyes_closed": test[test.dataset.eq(REST)],
                        "photic": photo[photo.test_fold.eq(outer)],
                        "eyes_closed_matched": matched[matched.test_fold.eq(outer)],
                    }
                    for condition, rows in conditions.items():
                        pred, win_probs = predict_models(torch, seed_models, cache, rows, device)
                        predictions.append(pred.assign(condition=condition))
                        if condition == "photic":
                            pooled = aggregate_windows(
                                win_probs.assign(nominal_hz=rows.nominal_hz.to_numpy()), equal_rate=True
                            )
                            predictions.append(pooled.assign(condition="photic_equal_rate"))
                            fr = recalls(pooled)
                            fold_metric_rows.append(dict(
                                split_id=split_id, split_seed=s_seed, test_fold=outer,
                                epochs=chosen, participants=len(pooled),
                                balanced_accuracy=float(fr.mean()),
                                **{f"recall_{c}": float(fr[c]) for c in CLASSES},
                            ))

                pred_df = pd.concat(predictions, ignore_index=True).assign(split_id=split_id, split_seed=s_seed)
                all_pred_rows.append(pred_df)

                fsub = pd.DataFrame([r for r in fold_metric_rows if r["split_id"] == split_id])
                f_bas = fsub["balanced_accuracy"].to_numpy()
                for condition, frame in pred_df.groupby("condition"):
                    r = recalls(frame)
                    row = dict(
                        split_id=split_id,
                        split_seed=s_seed,
                        condition=condition,
                        participants=len(frame),
                        balanced_accuracy=float(r.mean()),
                        **{f"recall_{c}": float(r[c]) for c in CLASSES},
                        elapsed_seconds=round(time.perf_counter() - split_start, 2),
                    )
                    if condition == "photic_equal_rate":
                        row.update(
                            fold_ba_min=float(f_bas.min()),
                            fold_ba_max=float(f_bas.max()),
                            fold_ba_span=float(f_bas.max() - f_bas.min()),
                            fold_ba_mean=float(f_bas.mean()),
                            fold_ba_sd=float(f_bas.std(ddof=1)) if len(f_bas) > 1 else 0.0,
                        )
                    split_metric_rows.append(row)

                eq_ba = float(
                    [r["balanced_accuracy"] for r in split_metric_rows if r["split_id"] == split_id and r["condition"] == "photic_equal_rate"][0]
                )
                rest_ba = float(
                    [r["balanced_accuracy"] for r in split_metric_rows if r["split_id"] == split_id and r["condition"] == "eyes_closed_matched"][0]
                )
                print(
                    f"Completed split {split_id} ({time.perf_counter() - split_start:.1f}s): "
                    f"photic_equal_rate={eq_ba:.4f}, eyes_closed_matched={rest_ba:.4f}, "
                    f"fold_range=[{f_bas.min():.4f}, {f_bas.max():.4f}]",
                    flush=True,
                )
        finally:
            close_memmap(cache)

    pd.DataFrame(assign_rows).to_csv(out / "split_assignments.csv", index=False)
    sm_df = pd.DataFrame(split_metric_rows)
    sm_df.to_csv(out / "split_metrics.csv", index=False)
    fm_df = pd.DataFrame(fold_metric_rows)
    fm_df.to_csv(out / "fold_metrics.csv", index=False)
    pd.concat(all_pred_rows, ignore_index=True).to_csv(out / "participant_predictions.csv", index=False)

    # Summarize fresh splits (split_id > 0) alongside canonical archived split (62.87%)
    fresh_sm = sm_df[sm_df["split_id"] > 0]
    summary = {"mode": mode_tag, "n_fresh_splits": int(fresh_sm["split_id"].nunique()), "conditions": {}}
    for cond, g in fresh_sm.groupby("condition"):
        vals = g["balanced_accuracy"].to_numpy()
        sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        sem = sd / max(np.sqrt(len(vals)), 1.0)
        cdict = {
            "mean_ba": float(vals.mean()),
            "sd_ba": sd,
            "sem_ba": float(sem),
            "median_ba": float(np.median(vals)),
            "min_ba": float(vals.min()),
            "max_ba": float(vals.max()),
            "mean_recalls": {c: float(g[f"recall_{c}"].mean()) for c in CLASSES},
            "sd_recalls": {c: float(g[f"recall_{c}"].std(ddof=1)) if len(vals) > 1 else 0.0 for c in CLASSES},
        }
        if cond == "photic_equal_rate":
            cdict["mean_fold_span"] = float(g["fold_ba_span"].mean())
            cdict["min_max_fold_span"] = [float(g["fold_ba_span"].min()), float(g["fold_ba_span"].max())]
            cdict["mean_fold_sd"] = float(g["fold_ba_sd"].mean())
        summary["conditions"][cond] = cdict

    ref_eq = pd.read_csv(RESULTS / "photic_equal_rate" / "participant_predictions.csv").query("aggregation=='equal_rate'")
    summary["canonical_split_reference_ba"] = float(recalls(ref_eq).mean())
    (out / "robustness_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    record = dict(
        mode=mode_tag,
        alignment_mode="paired_distill",
        epoch_selection_condition="eyes_closed_matched",
        n_splits=len(split_specs),
        split_ids=[s[0] for s in split_specs],
        refit_seeds=n_seeds,
        max_epochs=epochs,
        learning_rate=args.lr,
        spectral_bands_hz=BAND_EDGES_HZ,
        channels=channels,
        classes=CLASSES.tolist(),
        elapsed_seconds=time.perf_counter() - start,
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        raw_sha256=raw_hashes,
        file_sha256={
            str(p): checksum(ROOT / p)
            for p in [*FILES, Path("scripts/train_spectral_cdan.py"), Path("scripts/run_multisplit_distillation.py")]
        },
    )
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("\n--- Multi-Split Fresh Retraining Summary (split_id > 0) ---")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
