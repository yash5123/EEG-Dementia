"""Local Step-2 pilot: ICA artifact removal on long photic segments + SSVEP & frozen-model check."""
import json
from pathlib import Path
import sys
import warnings

import mne
import numpy as np
import pandas as pd
from scipy.signal import periodogram
from scipy.special import softmax
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eeg_signal import FS, GUARD, prepare_signal, read_signal
from evaluate_equal_rate_photic import paired_bootstrap_delta
from train_bandpower_baseline import BANDS, CLASSES, PHOTO, ROOT, TABLES, fit_source
from train_spectral_cdan import make_dual_model

mne.set_log_level("WARNING")
DATA = ROOT / "data"
RESULTS = ROOT / "results"
AUDIT_DIR = RESULTS / "photic_blinded_audit"
ICA_DIR = RESULTS / "photic_ica_pilot"
REF_CKPT_DIR = RESULTS / "spectral_paired_distill_matchedval_packed" / "20261209T112943347875Z_full"

FRONTAL = ("Fp1", "Fp2")
LATERAL = ("F7", "F8", "T3", "T4", "T5", "T6")
POSTERIOR = ("O1", "O2", "P3", "P4")
OCCIPITAL = ("O1", "O2")


def band_power(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float, exclude_hz=()) -> np.ndarray:
    df = float(freqs[1] - freqs[0])
    mask = (freqs >= lo) & (freqs <= hi)
    for h in exclude_hz:
        if h > 0:
            mask &= np.abs(freqs - h) > 1.5
    if not np.any(mask):
        return np.zeros(psd.shape[:-1], dtype=float)
    return psd[..., mask].sum(axis=-1) * df


def snr_at_hz(freqs: np.ndarray, spectrum_1d: np.ndarray, target_hz: float) -> float:
    if target_hz <= 1.5 or target_hz > float(freqs[-1]) - 1.5:
        return np.nan
    idx = int(np.argmin(np.abs(freqs - target_hz)))
    ref_idx = idx + np.array([-3, -2, 2, 3], dtype=int)
    ref_idx = ref_idx[(ref_idx >= 1) & (ref_idx < len(freqs))]
    sig = max(float(spectrum_1d[idx]), 1e-20)
    noise = max(float(spectrum_1d[ref_idx].mean()), 1e-20)
    return float(10.0 * np.log10(sig / noise))


def fit_and_clean_subject(raw_uv: np.ndarray, filt_uv: np.ndarray, bad_mask: np.ndarray,
                          ch_names: list, win_spans: list):
    """Fit FastICA on >=1 Hz clean continuous photic segments, apply to 0.5-45 Hz CAR windows."""
    # Baseline 0.5-45 Hz CAR in microvolts
    car_uv = filt_uv - filt_uv.mean(axis=0, keepdims=True)

    # Create MNE RawArray in Volts (CAR referenced) for fit (1-45 Hz) and apply (0.5-45 Hz)
    info = mne.create_info(ch_names=ch_names, sfreq=float(FS), ch_types="eeg")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        montage = mne.channels.make_standard_montage("standard_1020")
        info.set_montage(montage, on_missing="ignore")

    finite_mask = np.all(np.isfinite(car_uv), axis=0)
    car_safe = np.nan_to_num(car_uv, nan=0.0, posinf=0.0, neginf=0.0)
    raw_05_45 = mne.io.RawArray(car_safe * 1e-6, info, verbose=False)
    # 1 Hz high-pass copy strictly for ICA decomposition stability
    raw_fit_full = raw_05_45.copy().filter(l_freq=1.0, h_freq=None, method="fir", verbose=False)

    # Exclude raw-amplitude spikes (> 250 uV deviation) or pre-flagged suspect samples during ICA fit,
    # keeping contiguous clean stretches across the full recording.
    clean_mask = (~bad_mask) & finite_mask & (np.max(np.abs(car_safe), axis=0) <= 250.0)
    fit_data = raw_fit_full.get_data()[:, clean_mask]
    if fit_data.shape[1] < 10 * FS:
        relaxed = finite_mask & (np.max(np.abs(car_safe), axis=0) <= 500.0)
        fit_data = raw_fit_full.get_data()[:, relaxed]
    if fit_data.shape[1] < 5 * FS:
        fit_data = raw_fit_full.get_data()[:, finite_mask]
    fit_raw = mne.io.RawArray(fit_data, info, verbose=False)
    fit_raw.set_eeg_reference("average", projection=False, verbose=False)

    # Compute numerical rank cleanly in microvolt scaling to avoid underflow
    svals = np.linalg.svd((fit_data - fit_data.mean(axis=1, keepdims=True)) * 1e6, compute_uv=False)
    rank = int(np.sum(svals > 1e-4 * max(float(svals[0]), 1e-12)))
    n_comp = max(8, min(18, rank))

    ica = mne.preprocessing.ICA(n_components=n_comp, method="fastica", max_iter=500, random_state=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ica.fit(fit_raw, decim=2, verbose=False)

    # 1. Identify EOG/blink ICs via frontal Fp1/Fp2 correlation + anterior topography check
    eog_inds = []
    for fch in FRONTAL:
        inds, _ = ica.find_bads_eog(fit_raw, ch_name=fch, threshold=2.5, verbose=False)
        eog_inds.extend(int(i) for i in inds)
    eog_inds = sorted(set(eog_inds))

    # Topography + spatial safety check: only retain genuine frontal-predominant ICs for EOG
    mixing = ica.get_components()  # (19, n_comp)
    ch_idx = {c: i for i, c in enumerate(ch_names)}
    fp_pos = [ch_idx[c] for c in FRONTAL]
    occ_pos = [ch_idx[c] for c in OCCIPITAL]
    clean_eog_inds = []
    for k in range(ica.n_components_):
        w = mixing[:, k] ** 2
        w_sum = max(float(w.sum()), 1e-20)
        fp_share = float(w[fp_pos].sum() / w_sum)
        occ_share = float(w[occ_pos].sum() / w_sum)
        if ((k in eog_inds) and (fp_share > occ_share * 1.5)) or (fp_share >= 0.48 and occ_share < 0.12):
            clean_eog_inds.append(k)
    clean_eog_inds = sorted(set(clean_eog_inds))

    # 2. Identify peripheral muscle EMG ICs via MNE ICLabel-like heuristic (high-freq slope + spatial peripheral)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        musc_inds, musc_scores = ica.find_bads_muscle(fit_raw, threshold=0.5, verbose=False)
    clean_musc_inds = []
    for k in [int(i) for i in musc_inds]:
        w = mixing[:, k] ** 2
        w_sum = max(float(w.sum()), 1e-20)
        occ_share = float(w[occ_pos].sum() / w_sum)
        if occ_share < 0.20:
            clean_musc_inds.append(k)
    clean_musc_inds = sorted(set(clean_musc_inds))

    # Cap total exclusion so at least 10 neural components remain
    eog_musc_inds = sorted(set(clean_eog_inds) | set(clean_musc_inds))
    if len(eog_musc_inds) > ica.n_components_ - 10:
        ranked_musc = sorted(clean_musc_inds, key=lambda k: float(musc_scores[k]), reverse=True)
        keep_room = max(0, (ica.n_components_ - 10) - len(clean_eog_inds))
        eog_musc_inds = sorted(set(clean_eog_inds) | set(ranked_musc[:keep_room]))

    # Reconstruct strictly on stacked accepted windows via MNE ICA (instantaneous linear unmixing/mixing)
    win_stack = np.concatenate([car_safe[:, s0:s1] for s0, s1 in win_spans], axis=1)
    win_raw = mne.io.RawArray(win_stack * 1e-6, info, verbose=False)

    ica.exclude = clean_eog_inds
    eog_stack = ica.apply(win_raw.copy(), verbose=False).get_data() * 1e6
    ica.exclude = eog_musc_inds
    both_stack = ica.apply(win_raw.copy(), verbose=False).get_data() * 1e6

    n_w = len(win_spans)
    win_len = 1000
    wins_base = [car_safe[:, s0:s1] for s0, s1 in win_spans]
    wins_eog = [eog_stack[:, i * win_len:(i + 1) * win_len] for i in range(n_w)]
    wins_both = [both_stack[:, i * win_len:(i + 1) * win_len] for i in range(n_w)]

    meta = {
        "fit_clean_seconds": float(fit_data.shape[1] / FS),
        "n_components": int(ica.n_components_),
        "n_ic_eog": int(len(clean_eog_inds)),
        "n_ic_muscle": int(len(clean_musc_inds)),
        "n_ic_both": int(len(eog_musc_inds)),
    }
    return wins_base, wins_eog, wins_both, meta


def window_signal_stats(win_arr: np.ndarray, hz: int, ch_idx: dict) -> dict:
    """Measure window-level blink, EMG, and occipital SSVEP metrics."""
    freqs, psd = periodogram(win_arr, fs=FS, window="hann", axis=-1)
    occ_psd = psd[[ch_idx[c] for c in OCCIPITAL]].mean(axis=0)
    fp_idx = [ch_idx[c] for c in FRONTAL]
    lat_idx = [ch_idx[c] for c in LATERAL]

    harm = (float(hz), float(2 * hz))
    hf_noharm = band_power(freqs, psd, 20.0, 45.0, exclude_hz=harm)
    lf_power = band_power(freqs, psd, 4.0, 15.0, exclude_hz=harm)
    emg_ratio = hf_noharm / np.maximum(lf_power, 1e-12)
    emg_rms = np.sqrt(hf_noharm)

    f_idx = int(np.argmin(np.abs(freqs - float(hz))))
    res = {
        "fp_ptp_uv": float(np.ptp(win_arr[fp_idx], axis=-1).max()),
        "lat_emg_rms_uv": float(emg_rms[lat_idx].max()),
        "lat_emg_ratio": float(emg_ratio[lat_idx].max()),
        "occ_snr_f_db": snr_at_hz(freqs, occ_psd, float(hz)),
        "occ_power_at_f": float(occ_psd[f_idx]),
    }
    for probe in (10, 15, 20, 30):
        res[f"snr_{probe}"] = snr_at_hz(freqs, occ_psd, float(probe))
    return res


def load_fold_models() -> dict:
    models = {}
    for fold in range(1, 6):
        ckpt = torch.load(REF_CKPT_DIR / f"fold_{fold}.pt", map_location="cpu", weights_only=False)
        fold_models = []
        for k in sorted(ckpt.keys()):
            m = make_dual_model(torch, mode="paired_distill", bottleneck_dim=64, two_head=False)
            m.load_state_dict(ckpt[k])
            m.eval()
            fold_models.append(m)
        models[fold] = fold_models
    return models


def predict_equal_rate(windows_df: pd.DataFrame, x_tensor: torch.Tensor, models: dict, arm_name: str) -> pd.DataFrame:
    """Evaluate frozen fold checkpoints on exact 255 windows with equal-rate participant averaging."""
    probs = np.zeros((len(windows_df), len(CLASSES)), dtype=np.float64)
    with torch.inference_mode():
        for fold, group in windows_df.groupby("test_fold", sort=True):
            idx = group.index.to_numpy()
            xb = x_tensor[idx]
            fold_prob = sum(m(xb).softmax(dim=1) for m in models[int(fold)]) / float(len(models[int(fold)]))
            probs[idx] = fold_prob.numpy()

    wdf = windows_df.copy()
    wdf[CLASSES.tolist()] = probs
    by_rate = wdf.groupby(["subject", "diagnosis", "test_fold", "nominal_hz"])[CLASSES.tolist()].mean().reset_index()
    part = by_rate.groupby(["subject", "diagnosis", "test_fold"])[CLASSES.tolist()].mean().reset_index()
    part["prediction"] = CLASSES[part[CLASSES].to_numpy().argmax(axis=1)]
    part["arm"] = arm_name
    return part


def main():
    ICA_DIR.mkdir(parents=True, exist_ok=True)
    eq_ref = pd.read_csv(RESULTS / "photic_equal_rate" / "participant_predictions.csv").query("aggregation=='equal_rate'")
    unblind = pd.read_csv(AUDIT_DIR / "unblinded_participant_table.csv")

    packed = pd.read_csv(RESULTS / "photic_coverage" / "packed_candidates.csv")
    folds = pd.read_csv(TABLES / "participant_folds.csv")
    windows_df = packed.merge(folds, on="subject", how="inner").sort_values(["subject", "start_sample"]).reset_index(drop=True)
    assert len(windows_df) == 255 and windows_df["subject"].nunique() == 73

    records = pd.read_csv(TABLES / "recordings.csv").query("dataset == @PHOTO and source == 'raw'").set_index("subject")
    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    suspects = pd.read_csv(TABLES / "suspect_intervals.csv").query("dataset == @PHOTO and source == 'raw'")

    arms = ("baseline", "ica_eog", "ica_eog_muscle")
    tensors = {arm: np.zeros((len(windows_df), 19, 1000), dtype=np.float32) for arm in arms}
    win_metrics = []
    meta_rows = []
    ch_names_ref = None

    for sid, group in windows_df.groupby("subject", sort=True):
        rec = records.loc[sid]
        _, raw, ch_names = read_signal(rec)
        if ch_names_ref is None:
            ch_names_ref = ch_names
        ch_idx = {c: i for i, c in enumerate(ch_names)}
        ov = overlaps.loc[sid].copy()
        if ov.classification == "candidate_only":
            for pfx in ("closed", "photo"):
                ov[pfx + "_end_seconds"] = ov[pfx + "_start_seconds"]
        sus = suspects[suspects["subject"] == sid]
        _, _, bad, filt = prepare_signal(raw, ov, sus, True, guard=GUARD)

        spans = [(int(r.start_sample), int(r.end_sample)) for r in group.itertuples()]
        wins_base, wins_eog, wins_both, meta = fit_and_clean_subject(raw, filt, bad, ch_names, spans)
        meta["subject"] = sid
        meta_rows.append(meta)

        sig_map = {"baseline": wins_base, "ica_eog": wins_eog, "ica_eog_muscle": wins_both}
        for w_pos, row in enumerate(group.itertuples()):
            s0, s1, hz = int(row.start_sample), int(row.end_sample), int(row.nominal_hz)
            for arm in arms:
                y = sig_map[arm][w_pos]
                y = y - y.mean(axis=0, keepdims=True)
                tensors[arm][row.Index] = (y / 20.0).astype(np.float32)
                st = window_signal_stats(y, hz, ch_idx)
                st.update({"arm": arm, "subject": sid, "diagnosis": row.diagnosis, "test_fold": row.test_fold,
                           "start_sample": s0, "end_sample": s1, "nominal_hz": hz})
                win_metrics.append(st)

    meta_df = pd.DataFrame(meta_rows)
    wmet_df = pd.DataFrame(win_metrics)
    meta_df.to_csv(ICA_DIR / "ica_fit_metadata.csv", index=False)
    wmet_df.to_csv(ICA_DIR / "ica_window_signal_metrics.csv", index=False)

    # Check frozen equal-rate accuracy before vs after ICA
    models = load_fold_models()
    pred_frames = {}
    summary_rows = []
    for arm in arms:
        x_t = torch.from_numpy(tensors[arm])
        part = predict_equal_rate(windows_df, x_t, models, arm)
        pred_frames[arm] = part
        recs = {c: float((part.loc[part["diagnosis"] == c, "prediction"] == c).mean()) for c in CLASSES}
        ba = float(np.mean(list(recs.values())))
        summary_rows.append({
            "arm": arm,
            "participants": len(part),
            "windows": len(windows_df),
            "frozen_equal_rate_ba": ba,
            **{f"recall_{c}": recs[c] for c in CLASSES},
        })

    # Verify baseline matches saved 62.87% reference prediction-for-prediction
    base_chk = pred_frames["baseline"].sort_values("subject").reset_index(drop=True)
    ref_chk = eq_ref.sort_values("subject").reset_index(drop=True)
    max_prob_diff = float(np.abs(base_chk[CLASSES.tolist()].to_numpy() - ref_chk[CLASSES.tolist()].to_numpy()).max())
    exact_preds = bool((base_chk["prediction"] == ref_chk["prediction"]).all())

    # Paired bootstrap comparison (ICA - archived 62.87% baseline)
    eq_fmt = eq_ref[["subject", "diagnosis", "test_fold", "prediction"]].copy()
    comparisons = {}
    for arm in ("ica_eog", "ica_eog_muscle"):
        comp = paired_bootstrap_delta(pred_frames[arm][["subject", "diagnosis", "test_fold", "prediction"]], eq_fmt)
        # Also track change on the 26 misses & 11 lost_at_transfer
        mrg = unblind.merge(pred_frames[arm][["subject", "prediction"]], on="subject", how="inner")
        mrg["arm_hit"] = mrg["prediction"] == mrg["diagnosis"]
        miss_sub = mrg[mrg["miss_eq_ref"]]
        lt_sub = mrg[mrg["lost_at_transfer"]]
        comp["recovered_of_26_ref_misses"] = int(miss_sub["arm_hit"].sum())
        comp["recovered_of_11_lost_at_transfer"] = int(lt_sub["arm_hit"].sum())
        comparisons[arm] = comp

    # Fresh 5-fold supervised logistic bandpower check (tests whether ICA helps when model is trained on ICA)
    lin_rows = []
    for arm in arms:
        x_win = tensors[arm].astype(np.float64) * 20.0  # back to microvolts CAR
        freqs, psd = periodogram(x_win, fs=FS, window="hann", axis=-1)
        df = float(freqs[1] - freqs[0])
        bp_cols = []
        tot_p = np.maximum(band_power(freqs, psd, 0.5, 45.0), 1e-12)
        for lo, hi in BANDS:
            bp = np.maximum(band_power(freqs, psd, float(lo), float(hi)), 1e-12)
            bp_cols.append(np.log(bp / tot_p))
        feat_rel = np.concatenate(bp_cols, axis=1)  # (255, 95)
        bp_abs = [np.log(np.maximum(band_power(freqs, psd, float(lo), float(hi)), 1e-12)) for lo, hi in BANDS]
        feat_abs = np.concatenate(bp_abs, axis=1)
        for feat_kind, fmat in [("rel_log_bandpower", feat_rel), ("abs_log_bandpower", feat_abs)]:
            fdf = pd.concat([windows_df[["subject", "diagnosis", "test_fold", "nominal_hz"]], pd.DataFrame(fmat)], axis=1)
            part_f = fdf.groupby(["subject", "diagnosis", "test_fold", "nominal_hz"]).mean().groupby(
                ["subject", "diagnosis", "test_fold"]
            ).mean()
            meta_f = part_f.index.to_frame(index=False)
            x_part = part_f.to_numpy()
            oof_pred = np.empty(len(meta_f), dtype=object)
            for fold in sorted(meta_f["test_fold"].unique()):
                te = (meta_f["test_fold"] == fold).to_numpy()
                tr = ~te
                mean, scale, coef = fit_source(x_part[tr], meta_f.loc[tr])
                prob = softmax(((x_part[te] - mean) / scale) @ coef[:-1] + coef[-1], axis=1)
                oof_pred[te] = CLASSES[prob.argmax(axis=1)]
            recs = {c: float((oof_pred[meta_f["diagnosis"] == c] == c).mean()) for c in CLASSES}
            lin_rows.append({
                "feature_kind": feat_kind,
                "arm": arm,
                "balanced_accuracy": float(np.mean(list(recs.values()))),
                **{f"recall_{c}": recs[c] for c in CLASSES},
            })
    lin_df = pd.DataFrame(lin_rows)
    lin_df.to_csv(ICA_DIR / "ica_linear_bandpower_check.csv", index=False)

    # Summarize signal & SSVEP preservation across all 73 participants
    part_sig = (
        wmet_df.groupby(["arm", "subject", "diagnosis"])
        .agg(
            fp_max_ptp=("fp_ptp_uv", "max"),
            lat_emg_max_rms=("lat_emg_rms_uv", "max"),
            lat_emg_max_ratio=("lat_emg_ratio", "max"),
            occ_snr_mean=("occ_snr_f_db", "mean"),
            occ_power_f_mean=("occ_power_at_f", "mean"),
        )
        .reset_index()
    )

    # Dual-rate 10 Hz vs 15 Hz selectivity check (60 subjects with both 10 Hz and 15 Hz)
    driving_rows = []
    for arm in arms:
        sub_w = wmet_df[(wmet_df["arm"] == arm) & (wmet_df["nominal_hz"].isin([10, 15]))]
        wide = sub_w.groupby(["subject", "nominal_hz"])[["snr_10", "snr_15", "snr_20", "snr_30"]].mean().unstack("nominal_hz").dropna()
        driving_rows.append({
            "arm": arm,
            "dual_rate_n": len(wide),
            "probe_10_during_10_minus_15_db": float((wide["snr_10", 10] - wide["snr_10", 15]).mean()),
            "probe_20_during_10_minus_15_db": float((wide["snr_20", 10] - wide["snr_20", 15]).mean()),
            "probe_15_during_15_minus_10_db": float((wide["snr_15", 15] - wide["snr_15", 10]).mean()),
        })
    driving_df = pd.DataFrame(driving_rows)

    base_p = part_sig[part_sig["arm"] == "baseline"].set_index("subject")
    sig_summary = []
    for arm in arms:
        cur_p = part_sig[part_sig["arm"] == arm].set_index("subject")
        pwr_ret = cur_p["occ_power_f_mean"] / np.maximum(base_p["occ_power_f_mean"], 1e-12)
        snr_diff = cur_p["occ_snr_mean"] - base_p["occ_snr_mean"]
        sig_summary.append({
            "arm": arm,
            "med_fp_max_ptp_uv": round(float(cur_p["fp_max_ptp"].median()), 2),
            "med_lat_emg_rms_uv": round(float(cur_p["lat_emg_max_rms"].median()), 3),
            "med_lat_emg_ratio": round(float(cur_p["lat_emg_max_ratio"].median()), 3),
            "med_occ_snr_db": round(float(cur_p["occ_snr_mean"].median()), 3),
            "med_snr_delta_vs_base_db": round(float(snr_diff.median()), 3),
            "pct_losing_gt_1db_snr": round(float((snr_diff < -1.0).mean() * 100.0), 1),
            "med_f_power_retained_pct": round(float(pwr_ret.median() * 100.0), 1),
        })

    pd.DataFrame(summary_rows).to_csv(ICA_DIR / "frozen_eval_summary.csv", index=False)
    pd.concat(pred_frames.values(), ignore_index=True).to_csv(ICA_DIR / "frozen_participant_predictions.csv", index=False)
    driving_df.to_csv(ICA_DIR / "ssvep_driving_preservation.csv", index=False)
    pd.DataFrame(sig_summary).to_csv(ICA_DIR / "signal_cleaning_summary.csv", index=False)
    report = {
        "baseline_reproduction_check": {"exact_predictions": exact_preds, "max_prob_diff": max_prob_diff},
        "ica_fit_medians": {
            "fit_clean_seconds": float(meta_df["fit_clean_seconds"].median()),
            "n_ic_eog_mean": float(meta_df["n_ic_eog"].mean()),
            "n_ic_muscle_mean": float(meta_df["n_ic_muscle"].mean()),
            "n_ic_both_mean": float(meta_df["n_ic_both"].mean()),
        },
        "paired_bootstrap_vs_6287": comparisons,
    }
    (ICA_DIR / "ica_pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Baseline reproduction match: exact_preds={exact_preds}, max_prob_diff={max_prob_diff:.2e}")
    print("\n--- Signal Cleaning & Flash SSVEP Preservation (73 participants, 255 windows) ---")
    print(pd.DataFrame(sig_summary).to_string(index=False))
    print("\n--- 10/15 Hz Photic Driving Selectivity Preservation (n=60) ---")
    print(driving_df.to_string(index=False))
    print("\n--- Frozen 62.87% Model Evaluated on ICA-Cleaned Photic Windows (Zero Retraining) ---")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("\n--- Paired Comparison vs 62.87% (ICA - 62.87%) ---")
    print(json.dumps(comparisons, indent=2))
    print("\n--- Fresh 5-Fold Supervised Bandpower Check on ICA Windows ---")
    print(lin_df.to_string(index=False))


if __name__ == "__main__":
    main()
