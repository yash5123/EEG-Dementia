"""Unblind the locked Stage-1 EEG signal-quality audit and test frozen-model split robustness."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_bandpower_baseline import CLASSES, ROOT, TABLES

RESULTS = ROOT / "results"

AUDIT_DIR = RESULTS / "photic_blinded_audit"


def balanced_acc_and_recalls(df: pd.DataFrame, pred_col: str) -> dict:
    """Compute macro balanced accuracy and per-class recalls."""
    rec = {}
    for cls in CLASSES:
        sub = df[df["diagnosis"] == cls]
        rec[cls] = float((sub[pred_col] == cls).mean()) if len(sub) else np.nan
    ba = float(np.nanmean([rec[c] for c in CLASSES]))
    return {"balanced_accuracy": ba, **{f"recall_{c}": rec[c] for c in CLASSES}}


def single_full_dir(parent: Path) -> Path:
    matches = sorted(p for p in parent.glob("*_full") if p.is_dir())
    assert len(matches) == 1, f"Expected 1 *_full dir under {parent}, found {matches}"
    return matches[0]


def load_unblinded_table() -> pd.DataFrame:
    """Join locked Stage-1 audit onto diagnoses and model predictions."""
    key = pd.read_csv(AUDIT_DIR / "unblinding_key.csv")
    audit = pd.read_csv(AUDIT_DIR / "blinded_audit.csv")
    metrics = pd.read_csv(AUDIT_DIR / "blinded_metrics.csv")
    folds = pd.read_csv(TABLES / "participant_folds.csv")

    merged = (
        key.merge(folds, on="subject", how="inner")
        .merge(audit, on="blind_id", how="inner")
        .merge(
            metrics[[
                "blind_id", "fp_max_ptp_uv", "fp_med_ptp_uv", "fp_max_delta_rms_uv",
                "fp_post_delta_ratio_max", "lat_emg_ratio_max", "lat_emg_rms_max_uv",
                "max_emg_rms_max_uv", "raw_max_abs_uv", "raw_max_step_uv",
                "raw_const_run_max", "raw_min_ch_std_uv", "ipi_max_rel_err_max",
                "dist_to_closed_eyes_s_min", "occ_snr_f_mean_db", "occ_snr_f_min_db",
                "occ_snr_2f_mean_db",
            ]],
            on="blind_id", how="inner",
        )
    )
    assert len(merged) == 73

    # Primary 62.87% equal-rate reference
    eq = pd.read_csv(RESULTS / "photic_equal_rate" / "participant_predictions.csv")
    eq = eq[eq["aggregation"] == "equal_rate"][["subject", "prediction", "AD", "FTD", "HC"]].rename(
        columns={"prediction": "pred_eq_ref", "AD": "prob_eq_AD", "FTD": "prob_eq_FTD", "HC": "prob_eq_HC"}
    )
    merged = merged.merge(eq, on="subject", how="inner")

    # Packed distill rest predictions (eyes_closed = official 11 lost_at_transfer; eyes_closed_matched = secondary)
    packed_dir = single_full_dir(RESULTS / "spectral_paired_distill_matchedval_packed")
    pk = pd.read_csv(packed_dir / "participant_predictions.csv")
    rest_ec = pk[pk["condition"] == "eyes_closed"][["subject", "prediction"]].rename(
        columns={"prediction": "pred_rest_ec"}
    )
    rest_m = pk[pk["condition"] == "eyes_closed_matched"][["subject", "prediction"]].rename(
        columns={"prediction": "pred_rest_matched"}
    )
    merged = merged.merge(rest_ec, on="subject", how="inner").merge(rest_m, on="subject", how="inner")

    # Unified fusion (guard 3500)
    uf_dir = single_full_dir(RESULTS / "unified_fusion_extra87_guard3500")
    uf = pd.read_csv(uf_dir / "participant_predictions.csv")
    uf_eq = uf[uf["condition"] == "photic_equal_rate"][["subject", "prediction"]].rename(
        columns={"prediction": "pred_unified_eq"}
    )
    merged = merged.merge(uf_eq, on="subject", how="inner")

    # Participant-loss packed distill
    pl_dir = single_full_dir(RESULTS / "spectral_paired_distill_matchedval_packed_participant_loss")
    pl = pd.read_csv(pl_dir / "participant_predictions.csv")
    pl_eq = pl[pl["condition"] == "photic_equal_rate"][["subject", "prediction"]].rename(
        columns={"prediction": "pred_partloss_eq"}
    )
    merged = merged.merge(pl_eq, on="subject", how="inner")

    # Supervised photic CNN
    sup_dir = single_full_dir(RESULTS / "supervised_photic_cnn")
    sup = pd.read_csv(sup_dir / "participant_predictions.csv")[["subject", "prediction"]].rename(
        columns={"prediction": "pred_supervised_cnn"}
    )
    merged = merged.merge(sup, on="subject", how="inner")

    merged["hit_eq_ref"] = merged["pred_eq_ref"] == merged["diagnosis"]
    merged["miss_eq_ref"] = ~merged["hit_eq_ref"]
    merged["hit_rest_ec"] = merged["pred_rest_ec"] == merged["diagnosis"]
    merged["hit_rest_matched"] = merged["pred_rest_matched"] == merged["diagnosis"]
    merged["lost_at_transfer"] = merged["hit_rest_ec"] & merged["miss_eq_ref"]
    merged["lost_at_transfer_matched"] = merged["hit_rest_matched"] & merged["miss_eq_ref"]
    merged["miss_both_transfer"] = merged["miss_eq_ref"] & (merged["pred_unified_eq"] != merged["diagnosis"])
    merged["miss_all_three_cnn"] = merged["miss_both_transfer"] & (merged["pred_supervised_cnn"] != merged["diagnosis"])
    assert len(merged) == 73
    return merged.sort_values("subject").reset_index(drop=True)


def compare_groups(df: pd.DataFrame, group_col: str, group_name: str) -> pd.DataFrame:
    """Compare locked artifact & coverage features between group_col==True (misses) vs False (hits)."""
    pos = df[df[group_col] == True]
    neg = df[df[group_col] == False]
    rows = []

    binary_cols = [
        "residual_blink_140uv", "residual_blink_100uv",
        "muscle_rms_flagged", "muscle_ratio_flagged", "muscle_any_flagged",
        "raw_step_or_drift_flagged", "closed_eyes_post_window_lt1s",
        "low_coverage_le4s", "weak_ssvep_lt5db", "removable_artifact_any",
    ]
    for col in binary_cols:
        a = int(pos[col].sum())
        b = int(len(pos) - a)
        c = int(neg[col].sum())
        d = int(len(neg) - c)
        odds, pval = fisher_exact([[a, b], [c, d]], alternative="two-sided")
        rows.append({
            "comparison": group_name,
            "feature": col,
            "type": "binary",
            "miss_n": len(pos),
            "hit_n": len(neg),
            "miss_rate_or_med": f"{a}/{len(pos)} ({100.0 * a / len(pos):.1f}%)",
            "hit_rate_or_med": f"{c}/{len(neg)} ({100.0 * c / len(neg):.1f}%)",
            "delta_miss_minus_hit": round(100.0 * (a / len(pos) - c / len(neg)), 2),
            "test": "fisher_exact",
            "p_value": float(pval),
        })

    cont_cols = [
        "accepted_windows", "accepted_seconds", "eligible_open_eye_seconds",
        "total_photic_block_seconds", "guard_lost_seconds", "amp_lost_seconds",
        "fp_max_ptp_uv", "fp_med_ptp_uv", "fp_max_delta_rms_uv",
        "lat_emg_rms_max_uv", "max_emg_rms_max_uv", "lat_emg_ratio_max",
        "raw_max_abs_uv", "raw_max_step_uv", "occ_snr_f_mean_db",
    ]
    for col in cont_cols:
        x = pos[col].to_numpy(dtype=float)
        y = neg[col].to_numpy(dtype=float)
        _, pval = mannwhitneyu(x, y, alternative="two-sided")
        rows.append({
            "comparison": group_name,
            "feature": col,
            "type": "continuous",
            "miss_n": len(pos),
            "hit_n": len(neg),
            "miss_rate_or_med": f"med {np.median(x):.2f} [IQR {np.quantile(x, 0.25):.2f}-{np.quantile(x, 0.75):.2f}]",
            "hit_rate_or_med": f"med {np.median(y):.2f} [IQR {np.quantile(y, 0.25):.2f}-{np.quantile(y, 0.75):.2f}]",
            "delta_miss_minus_hit": round(float(np.median(x) - np.median(y)), 3),
            "test": "mannwhitney_u",
            "p_value": float(pval),
        })
    return pd.DataFrame(rows)


def diagnosis_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize blinded features across true diagnostic groups."""
    rows = []
    for cls in CLASSES:
        sub = df[df["diagnosis"] == cls]
        rows.append({
            "diagnosis": cls,
            "n": len(sub),
            "eq_ref_acc": round(float(sub["hit_eq_ref"].mean()), 4),
            "blink_140uv": f"{int(sub['residual_blink_140uv'].sum())}/{len(sub)}",
            "muscle_rms": f"{int(sub['muscle_rms_flagged'].sum())}/{len(sub)}",
            "muscle_any": f"{int(sub['muscle_any_flagged'].sum())}/{len(sub)}",
            "raw_step_drift": f"{int(sub['raw_step_or_drift_flagged'].sum())}/{len(sub)}",
            "low_cov_le4s": f"{int(sub['low_coverage_le4s'].sum())}/{len(sub)}",
            "med_accepted_w": float(sub["accepted_windows"].median()),
            "med_elig_s": round(float(sub["eligible_open_eye_seconds"].median()), 2),
            "med_fp_ptp": round(float(sub["fp_max_ptp_uv"].median()), 1),
            "med_lat_emg_rms": round(float(sub["lat_emg_rms_max_uv"].median()), 2),
            "med_occ_snr_db": round(float(sub["occ_snr_f_mean_db"].median()), 2),
        })
    return pd.DataFrame(rows)


def stratified_split_indices(labels: np.ndarray, n_splits: int, rng: np.random.Generator) -> list:
    """Create one diagnosis-stratified 5-fold assignment of the 73 participants."""
    folds = [[] for _ in range(n_splits)]
    for cls in CLASSES:
        idx = np.flatnonzero(labels == cls).copy()
        rng.shuffle(idx)
        for i, item in enumerate(idx):
            folds[i % n_splits].append(int(item))
    return [np.array(f, dtype=int) for f in folds]


def split_robustness_analysis(df: pd.DataFrame, *, n_partitions: int = 2000, n_boot: int = 20000) -> dict:
    """Evaluate frozen-model fold spread and repeated stratified partition variability."""
    fold_rows = []
    for fold_id, group in df.groupby("test_fold", sort=True):
        s = balanced_acc_and_recalls(group, "pred_eq_ref")
        fold_rows.append({
            "test_fold": int(fold_id),
            "participants": len(group),
            "n_AD": int((group["diagnosis"] == "AD").sum()),
            "n_FTD": int((group["diagnosis"] == "FTD").sum()),
            "n_HC": int((group["diagnosis"] == "HC").sum()),
            "raw_accuracy": float((group["pred_eq_ref"] == group["diagnosis"]).mean()),
            **s,
        })
    fold_df = pd.DataFrame(fold_rows)
    orig_bas = fold_df["balanced_accuracy"].to_numpy()

    # Stratified participant bootstrap 95% CI on pooled 73 predictions
    rng = np.random.default_rng(42)
    labels = df["diagnosis"].to_numpy()
    preds = df["pred_eq_ref"].to_numpy()
    cls_idx = {c: np.flatnonzero(labels == c) for c in CLASSES}
    boot_bas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        rec_sum = 0.0
        for c in CLASSES:
            idx = cls_idx[c]
            pick = rng.choice(idx, size=len(idx), replace=True)
            rec_sum += float((preds[pick] == c).mean())
        boot_bas[b] = rec_sum / len(CLASSES)

    # Repeated stratified 5-fold re-partitioning of the SAME frozen predictions:
    # quantifies how much fold-level BA spread (min/max) and unweighted fold-mean BA move purely due to cohort partitioning.
    part_fold_mins = np.empty(n_partitions, dtype=float)
    part_fold_maxs = np.empty(n_partitions, dtype=float)
    part_fold_sds = np.empty(n_partitions, dtype=float)
    part_fold_means = np.empty(n_partitions, dtype=float)
    part_spans = np.empty(n_partitions, dtype=float)
    all_fold_bas = []

    prng = np.random.default_rng(20261210)
    for r in range(n_partitions):
        folds = stratified_split_indices(labels, 5, prng)
        fbas = np.array([
            np.mean([(preds[f][labels[f] == c] == c).mean() for c in CLASSES])
            for f in folds
        ], dtype=float)
        part_fold_mins[r] = float(fbas.min())
        part_fold_maxs[r] = float(fbas.max())
        part_fold_sds[r] = float(fbas.std(ddof=1))
        part_fold_means[r] = float(fbas.mean())
        part_spans[r] = float(fbas.max() - fbas.min())
        all_fold_bas.append(fbas)

    all_fold_bas = np.concatenate(all_fold_bas)
    overall = balanced_acc_and_recalls(df, "pred_eq_ref")
    summary = {
        "overall_pooled_balanced_accuracy": overall["balanced_accuracy"],
        "overall_recalls": {c: overall[f"recall_{c}"] for c in CLASSES},
        "original_fold_scores": fold_df.to_dict(orient="records"),
        "original_fold_ba_min": float(orig_bas.min()),
        "original_fold_ba_max": float(orig_bas.max()),
        "original_fold_ba_span": float(orig_bas.max() - orig_bas.min()),
        "original_fold_ba_mean": float(orig_bas.mean()),
        "original_fold_ba_sd": float(orig_bas.std(ddof=1)),
        "stratified_bootstrap_20k": {
            "mean": float(boot_bas.mean()),
            "sd": float(boot_bas.std(ddof=1)),
            "ci95_low": float(np.quantile(boot_bas, 0.025)),
            "ci95_high": float(np.quantile(boot_bas, 0.975)),
        },
        "repeated_stratified_5fold_repartitioning": {
            "partitions": n_partitions,
            "note": (
                "Re-partitions the frozen 73 out-of-fold predictions into 2000 diagnosis-stratified "
                "5-fold assignments (no weight retraining); measures pure fold-membership variance "
                "for 14-15 participant test folds."
            ),
            "single_fold_ba_p05_p50_p95": [
                float(np.quantile(all_fold_bas, 0.05)),
                float(np.quantile(all_fold_bas, 0.50)),
                float(np.quantile(all_fold_bas, 0.95)),
            ],
            "median_min_fold_ba": float(np.median(part_fold_mins)),
            "median_max_fold_ba": float(np.median(part_fold_maxs)),
            "median_fold_span": float(np.median(part_spans)),
            "p90_fold_span": float(np.quantile(part_spans, 0.90)),
            "prob_span_ge_observed": float((part_spans >= float(orig_bas.max() - orig_bas.min())).mean()),
            "median_fold_sd": float(np.median(part_fold_sds)),
            "macro_fold_mean_ba_p025_p50_p975": [
                float(np.quantile(part_fold_means, 0.025)),
                float(np.quantile(part_fold_means, 0.50)),
                float(np.quantile(part_fold_means, 0.975)),
            ],
        },
    }
    return summary, fold_df


def main():
    df = load_unblinded_table()
    df.to_csv(AUDIT_DIR / "unblinded_participant_table.csv", index=False)

    comp_frames = [
        compare_groups(df, "miss_eq_ref", "eq_ref_miss_vs_hit"),
        compare_groups(df, "lost_at_transfer", "lost_at_transfer_vs_rest"),
        compare_groups(df, "miss_both_transfer", "miss_both_transfer_vs_others"),
    ]
    comp_df = pd.concat(comp_frames, ignore_index=True)
    comp_df.to_csv(AUDIT_DIR / "artifact_vs_outcome_stats.csv", index=False)

    diag_df = diagnosis_summary(df)
    diag_df.to_csv(AUDIT_DIR / "diagnosis_artifact_summary.csv", index=False)

    rob_summary, fold_df = split_robustness_analysis(df)
    fold_df.to_csv(AUDIT_DIR / "original_fold_scores.csv", index=False)
    (AUDIT_DIR / "split_robustness_summary.json").write_text(json.dumps(rob_summary, indent=2), encoding="utf-8")

    # Confusion matrix of 62.87% reference
    cm = pd.crosstab(df["diagnosis"], df["pred_eq_ref"], rownames=["True"], colnames=["Pred_62.87"])

    print(f"Unblinded {len(df)} participants. 62.87% ref misses: {int(df['miss_eq_ref'].sum())}, hits: {int(df['hit_eq_ref'].sum())}")
    print(f"Lost at transfer (hit rest_matched, missed photic_eq_ref): {int(df['lost_at_transfer'].sum())}")
    print(f"Missed BOTH photic_eq_ref & unified_fusion_eq: {int(df['miss_both_transfer'].sum())}")
    print(f"Missed ALL 3 CNNs (eq_ref + unified + supervised): {int(df['miss_all_three_cnn'].sum())}")
    print("\nConfusion Matrix (True vs Pred_62.87%):")
    print(cm.to_string())
    print("\nDiagnosis vs Blinded Features:")
    print(diag_df.to_string(index=False))
    print("\n--- Misses vs Hits on 62.87% Equal-Rate Reference ---")
    sub1 = comp_df[comp_df["comparison"] == "eq_ref_miss_vs_hit"]
    print(sub1[["feature", "miss_rate_or_med", "hit_rate_or_med", "delta_miss_minus_hit", "p_value"]].to_string(index=False))
    print("\n--- Lost-at-Transfer (11 subjects) vs Others ---")
    sub2 = comp_df[comp_df["comparison"] == "lost_at_transfer_vs_rest"]
    print(sub2[["feature", "miss_rate_or_med", "hit_rate_or_med", "delta_miss_minus_hit", "p_value"]].to_string(index=False))
    print("\n--- Original 5-Fold Scores (62.87% Equal-Rate Reference) ---")
    print(fold_df.to_string(index=False))
    print("\n--- Split Robustness Summary ---")
    print(json.dumps({
        "fold_min_to_max": [rob_summary["original_fold_ba_min"], rob_summary["original_fold_ba_max"]],
        "fold_span": rob_summary["original_fold_ba_span"],
        "stratified_bootstrap_ci95": [
            rob_summary["stratified_bootstrap_20k"]["ci95_low"],
            rob_summary["stratified_bootstrap_20k"]["ci95_high"],
        ],
        "repartition_2k": rob_summary["repeated_stratified_5fold_repartitioning"],
    }, indent=2))


if __name__ == "__main__":
    main()
