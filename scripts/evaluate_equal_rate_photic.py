"""Evaluate per-participant flicker-rate equal weighting on all 73 photic participants."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate_frozen_photic import KEY, RUNS, manifests
from train_spectral_cdan import (
    CLASSES, ROOT, build_cache, checksum, close_memmap, make_dual_model,
    predict_models, recalls, verify_raw,
)

PRIMARY_RUN = "spectral_paired_distill_matchedval_packed/20261209T112943347875Z_full"
MODELS = (
    ("packed_distill_flat", "paired_distill", False, PRIMARY_RUN, "packed"),
    ("packed_distill_two_head", "paired_distill", True,
     "spectral_paired_distill_matchedval_packed_two_head/20261210T055900928608Z_full", "packed"),
    ("frozen_paired_distill", "paired_distill", False, RUNS["paired_distill"], "canonical"),
    ("frozen_source_only", "source_only", False, RUNS["source_only"], "canonical"),
)
CLASS_LIST = CLASSES.tolist()


def aggregate_windows(win_df, *, equal_rate):
    """Aggregate window probabilities per participant either uniformly or equally across recorded rates."""
    if equal_rate:
        by_rate = win_df.groupby([*KEY, "nominal_hz"], sort=True)[CLASS_LIST].mean().reset_index()
        agg = by_rate.groupby(KEY, sort=True)[CLASS_LIST].mean()
        agg["rates"] = by_rate.groupby(KEY, sort=True).size()
    else:
        agg = win_df.groupby(KEY, sort=True)[CLASS_LIST].mean()
        agg["rates"] = win_df.groupby(KEY, sort=True).nominal_hz.nunique()
    agg["windows"] = win_df.groupby(KEY, sort=True).size()
    agg["prediction"] = CLASSES[agg[CLASS_LIST].to_numpy().argmax(axis=1)]
    return agg.reset_index()


def paired_bootstrap_delta(left_df, right_df, *, seed=42, replicates=20000):
    """Compute diagnosis-stratified paired balanced-accuracy difference and 95% bootstrap interval."""
    merged = left_df.set_index(KEY)[["prediction"]].join(
        right_df.set_index(KEY)[["prediction"]], lsuffix="_left", rsuffix="_right"
    )
    if len(merged) != len(left_df) or len(merged) != len(right_df):
        raise ValueError("Mismatched participant index in paired comparison")
    truth = merged.index.get_level_values("diagnosis")
    delta = merged["prediction_left"].eq(truth).astype(int) - merged["prediction_right"].eq(truth).astype(int)
    rng = np.random.default_rng(seed)
    draws = [
        rng.choice(group.to_numpy(), size=(replicates, len(group))).mean(axis=1)
        for _, group in delta.groupby(level="diagnosis")
    ]
    ci_low, ci_high = np.quantile(np.mean(draws, axis=0), [0.025, 0.975])
    return dict(
        participants=len(merged),
        balanced_accuracy_gain=float(delta.groupby(level="diagnosis").mean().mean()),
        ci95_low=float(ci_low),
        ci95_high=float(ci_high),
        corrected=int(delta.eq(1).sum()),
        newly_incorrect=int(delta.eq(-1).sum()),
    )


def evaluate_model_windows(mode, two_head, directory, data, cache, channels, device):
    """Run held-out fold checkpoints across all windows and verify flat aggregation against saved DGX outputs."""
    record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if (record["channels"] != channels or record["classes"] != CLASS_LIST
            or record["alignment_mode"] != mode or record["refit_seeds"] != 3):
        raise ValueError(f"Incompatible checkpoint metadata in {directory}")
    frames = []
    for fold, rows in data.groupby("test_fold", sort=True):
        bundle = torch.load(directory / f"fold_{fold}.pt", map_location="cpu", weights_only=True)
        if set(bundle) != {"seed_0", "seed_1", "seed_2"}:
            raise ValueError(f"Unexpected seeds in {directory / f'fold_{fold}.pt'}")
        models = []
        for seed_name in sorted(bundle):
            net = make_dual_model(torch, mode=mode, two_head=two_head)
            net.load_state_dict(bundle[seed_name])
            models.append(net.to(device))
        _, win_probs = predict_models(torch, models, cache, rows, device)
        win_probs["layout"] = rows["layout"].to_numpy()
        win_probs["nominal_hz"] = rows["nominal_hz"].to_numpy()
        win_probs["start_sample"] = rows["start_sample"].to_numpy()
        win_probs["end_sample"] = rows["end_sample"].to_numpy()
        frames.append(win_probs)
    return pd.concat(frames, ignore_index=True)


def verify_against_saved(win_df, native_layout, directory, label):
    """Verify flat CPU predictions reproduce the archived DGX photic run within float tolerances."""
    flat = aggregate_windows(win_df[win_df["layout"] == native_layout], equal_rate=False).set_index(KEY).sort_index()
    saved = (
        pd.read_csv(directory / "participant_predictions.csv")
        .query("condition == 'photic'")
        .set_index(KEY)
        .sort_index()
    )
    pd.testing.assert_index_equal(flat.index, saved.index)
    pd.testing.assert_frame_equal(flat[["prediction", "windows"]], saved[["prediction", "windows"]])
    max_diff = float(np.abs(flat[CLASS_LIST].to_numpy() - saved[CLASS_LIST].to_numpy()).max())
    if max_diff > 0.001:
        raise ValueError(f"{label}: flat max abs diff {max_diff:.6f} exceeds 0.001")
    return max_diff


def compute_stability(win_df):
    """Compare leave-one-window-out prediction flips under flat vs equal-rate aggregation."""
    rows = []
    for (sid, diag, fold), group in win_df.groupby(KEY, sort=True):
        eligible = len(group) > 1
        probs = group[CLASS_LIST].to_numpy(dtype=float)
        hz = group["nominal_hz"].to_numpy()
        flat_orig = CLASSES[probs.mean(axis=0).argmax()]
        rates = np.unique(hz)
        eq_orig = CLASSES[np.mean([probs[hz == r].mean(axis=0) for r in rates], axis=0).argmax()]
        flat_flips, eq_flips = 0, 0
        if eligible:
            for idx in range(len(group)):
                keep_probs = np.delete(probs, idx, axis=0)
                keep_hz = np.delete(hz, idx)
                flat_new = CLASSES[keep_probs.mean(axis=0).argmax()]
                eq_new = CLASSES[
                    np.mean([keep_probs[keep_hz == r].mean(axis=0) for r in np.unique(keep_hz)], axis=0).argmax()
                ]
                flat_flips += int(flat_new != flat_orig)
                eq_flips += int(eq_new != eq_orig)
        rows.append(dict(
            subject=sid,
            diagnosis=diag,
            test_fold=int(fold),
            windows=len(group),
            rates=int(len(rates)),
            eligible=eligible,
            flat_prediction=flat_orig,
            equal_rate_prediction=eq_orig,
            flat_flips=flat_flips if eligible else np.nan,
            equal_rate_flips=eq_flips if eligible else np.nan,
        ))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/photic_equal_rate")
    args = parser.parse_args()

    device = torch.device(args.device)
    data = manifests().reset_index(drop=True)
    raw_hashes = verify_raw(data)

    all_model_rows, primary_preds, primary_wins = [], None, None
    max_diffs = {}
    with tempfile.TemporaryDirectory() as tmp:
        cache, channels = build_cache(data, Path(tmp) / "windows.bin")
        try:
            for label, mode, two_head, rel_dir, native_layout in MODELS:
                model_dir = ROOT / "results" / rel_dir
                win_df = evaluate_model_windows(mode, two_head, model_dir, data, cache, channels, device)
                max_diffs[label] = verify_against_saved(win_df, native_layout, model_dir, label)
                for layout in ("packed", "canonical"):
                    sub = win_df[win_df["layout"] == layout]
                    flat_df = aggregate_windows(sub, equal_rate=False)
                    eq_df = aggregate_windows(sub, equal_rate=True)
                    r_flat, r_eq = recalls(flat_df), recalls(eq_df)
                    comp = paired_bootstrap_delta(eq_df, flat_df)
                    all_model_rows.append(dict(
                        model=label,
                        layout=layout,
                        participants=len(flat_df),
                        windows=int(sub.shape[0]),
                        flat_ba=float(r_flat.mean()),
                        equal_rate_ba=float(r_eq.mean()),
                        **{f"flat_{c}": float(r_flat[c]) for c in CLASSES},
                        **{f"equal_rate_{c}": float(r_eq[c]) for c in CLASSES},
                        **{k: v for k, v in comp.items() if k != "participants"},
                    ))
                    if label == "packed_distill_flat" and layout == "packed":
                        primary_wins = sub.copy()
                        primary_preds = pd.concat([
                            flat_df.assign(aggregation="flat"),
                            eq_df.assign(aggregation="equal_rate"),
                        ], ignore_index=True)
        finally:
            close_memmap(cache)

    stability_df = compute_stability(primary_wins)
    saved_stab = pd.read_csv(ROOT / "results" / PRIMARY_RUN / "participant_stability.csv").sort_values("subject").reset_index(drop=True)
    merged_stab = stability_df.sort_values("subject").reset_index(drop=True)
    pd.testing.assert_series_equal(merged_stab["eligible"], saved_stab["eligible"], check_names=False)
    pd.testing.assert_series_equal(merged_stab["flat_flips"], saved_stab["flips"], check_names=False)

    freq_rows = []
    for hz, hzg in primary_wins.groupby("nominal_hz", sort=True):
        hp = aggregate_windows(hzg, equal_rate=False)
        hr = recalls(hp)
        freq_rows.append(dict(
            nominal_hz=int(hz),
            participants=len(hp),
            windows=len(hzg),
            balanced_accuracy=float(hr.mean()),
            **{f"recall_{c}": float(hr[c]) for c in CLASSES},
        ))

    primary_metrics = []
    for agg_name in ("flat", "equal_rate"):
        sub = primary_preds[primary_preds["aggregation"] == agg_name]
        r = recalls(sub)
        primary_metrics.append(dict(
            aggregation=agg_name,
            participants=len(sub),
            windows=int(sub["windows"].sum()),
            balanced_accuracy=float(r.mean()),
            **{f"recall_{c}": float(r[c]) for c in CLASSES},
        ))

    flat_sub = primary_preds[primary_preds["aggregation"] == "flat"]
    eq_sub = primary_preds[primary_preds["aggregation"] == "equal_rate"]
    primary_comp = paired_bootstrap_delta(eq_sub, flat_sub)
    primary_comp_df = pd.DataFrame([dict(comparison="equal_rate_minus_flat", **primary_comp)])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(primary_metrics).to_csv(args.output_dir / "metrics.csv", index=False)
    primary_comp_df.to_csv(args.output_dir / "paired_comparisons.csv", index=False)
    primary_preds.to_csv(args.output_dir / "participant_predictions.csv", index=False)
    pd.DataFrame(freq_rows).to_csv(args.output_dir / "frequency_metrics.csv", index=False)
    stability_df.to_csv(args.output_dir / "stability_comparison.csv", index=False)
    pd.DataFrame(all_model_rows).to_csv(args.output_dir / "all_models_summary.csv", index=False)
    primary_wins.to_csv(args.output_dir / "window_predictions.csv", index=False)

    run_record = dict(
        primary_reference=PRIMARY_RUN,
        cohort_participants=73,
        packed_windows=int(len(primary_wins)),
        canonical_windows=int(data["layout"].eq("canonical").sum()),
        bootstrap_replicates=20000,
        bootstrap_seed=42,
        device=str(device),
        torch_version=str(torch.__version__),
        max_abs_prob_diff_vs_saved=max_diffs,
        stability_summary=dict(
            eligible=int(stability_df["eligible"].sum()),
            flat_changed_subjects=int(stability_df["flat_flips"].gt(0).sum()),
            flat_total_flips=int(stability_df["flat_flips"].fillna(0).sum()),
            equal_rate_changed_subjects=int(stability_df["equal_rate_flips"].gt(0).sum()),
            equal_rate_total_flips=int(stability_df["equal_rate_flips"].fillna(0).sum()),
        ),
        script_sha256=checksum(Path(__file__)),
        raw_sha256=raw_hashes,
    )
    (args.output_dir / "run.json").write_text(json.dumps(run_record, indent=2), encoding="utf-8")

    print("Max abs probability differences vs DGX archives:", max_diffs)
    print("\nPrimary 73-subject packed evaluation (flat vs equal_rate):")
    print(pd.DataFrame(primary_metrics).to_string(index=False))
    print("\nPaired comparison:")
    print(primary_comp_df.to_string(index=False))
    print("\nSingle-frequency performance on packed_distill_flat [packed]:")
    print(pd.DataFrame(freq_rows).to_string(index=False))
    print("\nAll models summary:")
    print(pd.DataFrame(all_model_rows)[["model", "layout", "flat_ba", "equal_rate_ba", "balanced_accuracy_gain", "corrected", "newly_incorrect", "ci95_low", "ci95_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
