"""73-fold Leave-One-Subject-Out (LOSO) comparison suite for best resting, matched-rest, and photic EEG models."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import periodogram
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_window_stability import omissions
from evaluate_equal_rate_photic import aggregate_windows
from evaluate_frozen_photic import manifests
from run_emg_robust_distillation import augment_lateral_emg, build_lateral_profile
from train_bandpower_baseline import CLASSES, FILES, OUTPUTS, PHOTO, REST, ROOT, checksum, verify_raw
from train_connectivity_cdan import (
    SRC_PER_PERSON, TGT_PER_PERSON, augment_domain_eeg, make_connectivity_cdan_model,
)
from train_dann import adaptation_rows
from train_source_cnn import BATCH, PER_PERSON, SEED, build_cache, class_weights, inputs, matched_rest, recalls
from train_spectral_cdan import (
    BAND_EDGES_HZ, FS, N_CH, N_TIME, augment_eeg, close_memmap, coral_loss, entropy_vec,
    extra_resting_rows, make_dual_model, sample_per_person, sample_target_matched,
)

CLASS_LIST = CLASSES.tolist()
LOSO_KEY = ["subject", "diagnosis", "test_fold"]
SUBJECT_KEY = ["subject", "diagnosis"]
OMISSION_COLS = [
    "arm", "subject", "fold", "diagnosis", "start_sample", "end_sample",
    "nominal_hz", "prediction_flat", "after_omission_flat", "changed_flat",
    "prediction_equal_rate", "after_omission_equal_rate", "changed_equal_rate",
]
STABILITY_COLS = [
    "arm", "subject", "diagnosis", "windows", "rates",
    "eligible", "omissions", "flips_flat", "flips_equal_rate",
]
ALL_NEURAL_ARMS = (
    "spectral_paired_distill",
    "spectral_emg_robust",
    "spectral_source_extra87",
    "connectivity_cdan_extra87",
)
ALL_ARMS = ("bandpower", *ALL_NEURAL_ARMS)
BANDS_5 = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
ARCHIVED_5FOLD_REFS = {
    "5fold_emg_robust_photic": (
        "spectral_paired_distill_matchedval_packed_emg_robust",
        "condition == 'photic_equal_rate'",
    ),
    "5fold_emg_robust_ec": (
        "spectral_paired_distill_matchedval_packed_emg_robust",
        "condition == 'eyes_closed'",
    ),
    "5fold_conn_cdan_extra87_ec": (
        "connectivity_cdan_extra87",
        "condition == 'eyes_closed'",
    ),
}


def exact_roc_auc(y_true_bool: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact Mann-Whitney U ROC-AUC with average-rank tie handling (no external ML package)."""
    y = np.asarray(y_true_bool, dtype=bool)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    auc = (ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def assert_identical_keys(left_df, right_df, keys, context):
    """Require non-empty, unique, identical participant keys across two frames."""
    if not len(left_df) or not len(right_df):
        raise ValueError(f"{context}: empty dataframe passed for key alignment")
    l_idx = left_df.set_index(keys).index
    r_idx = right_df.set_index(keys).index
    if not l_idx.is_unique or not r_idx.is_unique:
        raise ValueError(f"{context}: duplicate keys detected on {keys}")
    if set(l_idx) != set(r_idx):
        diff = sorted(set(l_idx) ^ set(r_idx))
        raise ValueError(f"{context}: participant key mismatch on {keys}: {diff[:5]}")


def equal_rate_omissions(probs: np.ndarray, nominal_hz: np.ndarray):
    """Leave-one-window-out predictions under equal-rate averaging (drops a rate if its last window is removed)."""
    if len(probs) <= 1:
        return []
    out = []
    for i in range(len(probs)):
        keep = np.arange(len(probs)) != i
        rem_p = probs[keep]
        rem_hz = nominal_hz[keep]
        rate_means = [rem_p[rem_hz == hz].mean(axis=0) for hz in np.unique(rem_hz)]
        out.append(CLASSES[np.mean(rate_means, axis=0).argmax()])
    return out


def paired_bootstrap_by_subject(left_df, right_df, *, seed=42, replicates=20000):
    """Diagnosis-stratified paired balanced-accuracy difference and 95% CI matched on subject/diagnosis."""
    assert_identical_keys(left_df, right_df, SUBJECT_KEY, "paired_bootstrap_by_subject")
    merged = left_df.set_index(SUBJECT_KEY)[["prediction"]].join(
        right_df.set_index(SUBJECT_KEY)[["prediction"]],
        lsuffix="_left", rsuffix="_right", how="inner", validate="one_to_one",
    )
    if len(merged) != len(left_df) or len(merged) != len(right_df) or merged.isna().any().any():
        raise ValueError("Mismatched participant set in paired bootstrap comparison")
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


def evaluate_full_decomposition(df, label, condition):
    """Compute 3-class and implied binary diagnostic metrics without external ML dependencies."""
    r = recalls(df)
    acc = float(df["prediction"].eq(df["diagnosis"]).mean())
    f1s = []
    for cls in CLASSES:
        tp = int(((df["diagnosis"] == cls) & (df["prediction"] == cls)).sum())
        fp = int(((df["diagnosis"] != cls) & (df["prediction"] == cls)).sum())
        fn = int(((df["diagnosis"] == cls) & (df["prediction"] != cls)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)

    dem_true = df["diagnosis"].ne("HC").to_numpy()
    dem_pred = df["prediction"].ne("HC").to_numpy()
    dem_score = 1.0 - df["HC"].to_numpy(dtype=float)
    dem_sens = float(dem_pred[dem_true].mean()) if dem_true.any() else float("nan")
    dem_spec = float((~dem_pred[~dem_true]).mean()) if (~dem_true).any() else float("nan")

    def pairwise(pos, neg):
        sub = df[df["diagnosis"].isin([pos, neg])]
        y_bin = sub["diagnosis"].eq(pos).to_numpy()
        p_pos = sub[pos].to_numpy(dtype=float)
        p_neg = sub[neg].to_numpy(dtype=float)
        score = p_pos / np.maximum(p_pos + p_neg, 1e-12)
        return float(((p_pos > p_neg) == y_bin).mean()), exact_roc_auc(y_bin, score)

    ad_hc_acc, ad_hc_auc = pairwise("AD", "HC")
    ftd_hc_acc, ftd_hc_auc = pairwise("FTD", "HC")
    ad_ftd_acc, ad_ftd_auc = pairwise("AD", "FTD")
    return dict(
        arm=label,
        condition=condition,
        participants=len(df),
        three_class_ba=float(r.mean()),
        three_class_acc=acc,
        three_class_macro_f1=float(np.mean(f1s)),
        recall_AD=float(r["AD"]),
        recall_FTD=float(r["FTD"]),
        recall_HC=float(r["HC"]),
        dem_vs_hc_acc=float((dem_true == dem_pred).mean()),
        dem_vs_hc_ba=float(0.5 * (dem_sens + dem_spec)),
        dem_vs_hc_sens=dem_sens,
        dem_vs_hc_spec=dem_spec,
        dem_vs_hc_auc=exact_roc_auc(dem_true, dem_score),
        ad_vs_hc_acc=ad_hc_acc,
        ad_vs_hc_auc=ad_hc_auc,
        ftd_vs_hc_acc=ftd_hc_acc,
        ftd_vs_hc_auc=ftd_hc_auc,
        ad_vs_ftd_acc=ad_ftd_acc,
        ad_vs_ftd_auc=ad_ftd_auc,
    )


def prepare_loso_dataset(extra_rest: bool = True):
    """Build combined dataset with canonical 5-fold matched rest intact and LOSO folds 1..73 assigned."""
    base_data = inputs()
    matched = matched_rest(base_data).copy()
    matched["orig_index"] = matched.index

    packed = manifests().query("layout == 'packed'").drop(columns="layout").copy()
    extra = extra_resting_rows(base_data) if extra_rest else base_data.iloc[0:0].copy()

    subjects_73 = sorted(base_data["subject"].unique())
    loso_map = {sid: idx + 1 for idx, sid in enumerate(subjects_73)}

    base_data = base_data.copy()
    base_data["test_fold"] = base_data["subject"].map(loso_map).astype(int)
    packed["test_fold"] = packed["subject"].map(loso_map).astype(int)
    matched["test_fold"] = matched["subject"].map(loso_map).astype(int)
    if len(extra):
        extra = extra.copy()
        extra["test_fold"] = 0

    all_data = pd.concat([base_data, packed, extra], ignore_index=True)
    matched_idx = matched["orig_index"].to_numpy()
    matched = all_data.loc[matched_idx].copy()

    n_base = len(base_data)
    n_photo = len(packed)
    photo = all_data.iloc[n_base : n_base + n_photo]
    paired_rest = all_data.iloc[:n_base][all_data.iloc[:n_base]["dataset"].eq(REST)]
    all_rest = all_data[all_data["dataset"].eq(REST)]

    # Strict validation across all 73 LOSO folds
    for k, held_sid in enumerate(subjects_73, start=1):
        dev_r = all_rest[all_rest["test_fold"].ne(k)]
        dev_p = photo[photo["test_fold"].ne(k)]
        te_r = paired_rest[paired_rest["test_fold"].eq(k)]
        te_m = matched[matched["test_fold"].eq(k)]
        te_p = photo[photo["test_fold"].eq(k)]
        assert held_sid not in set(dev_r["subject"])
        assert held_sid not in set(dev_p["subject"])
        assert set(te_r["subject"]) == {held_sid}
        assert set(te_m["subject"]) == {held_sid}
        assert set(te_p["subject"]) == {held_sid}
        assert set(dev_p["subject"]) == set(subjects_73) - {held_sid}

    return all_data, paired_rest, photo, matched, extra, subjects_73


def extract_bandpower_from_cache(cache, rows, *, chunk_size=2048):
    """Extract identical log-bandpower features directly from cached CAR waveforms in low-RAM chunks."""
    idx = rows.index.to_numpy()
    out_chunks = []
    freqs_ref = None
    df_ref = None
    for start in range(0, len(idx), chunk_size):
        sub_idx = idx[start : start + chunk_size]
        wins = np.asarray(cache[sub_idx], dtype=np.float64) * 20.0  # restore exact CAR microvolts
        f, density = periodogram(wins, fs=FS, window="hann", axis=2)
        if freqs_ref is None:
            freqs_ref = f
            df_ref = f[1] - f[0]
        powers = []
        for low, high in BANDS_5:
            bins = (freqs_ref >= low) & ((freqs_ref <= high) if high == 45 else (freqs_ref < high))
            powers.append(density[:, :, bins].sum(axis=2) * df_ref)
        out_chunks.append(np.log(np.maximum(np.concatenate(powers, axis=1), 1e-12)))
    feat = np.vstack(out_chunks) if out_chunks else np.empty((0, N_CH * len(BANDS_5)), dtype=np.float64)
    if not np.isfinite(feat).all():
        raise ValueError("Nonfinite bandpower features")
    return feat


def run_bandpower_loso(cache, all_rest, photo, matched, loso_folds):
    """Run participant-weighted L2 multinomial log-bandpower baseline under LOSO."""
    source_pool = all_rest[all_rest["test_fold"].ne(0)].copy()
    all_rows = pd.concat([source_pool, photo], ignore_index=False)
    unique_idx = np.unique(all_rows.index.to_numpy())
    row_pos = {idx: pos for pos, idx in enumerate(unique_idx)}
    feats = extract_bandpower_from_cache(cache, pd.DataFrame(index=unique_idx))

    preds = []
    for k in loso_folds:
        train_df = source_pool[source_pool["test_fold"].ne(k)]
        x_tr = feats[[row_pos[i] for i in train_df.index]]
        weights = 1.0 / train_df.groupby("subject")["subject"].transform("size").to_numpy()
        mean = np.average(x_tr, axis=0, weights=weights)
        scale = np.sqrt(np.average((x_tr - mean) ** 2, axis=0, weights=weights))
        scale[scale < 1e-12] = 1.0
        design = np.column_stack(((x_tr - mean) / scale, np.ones(len(x_tr))))
        truth = pd.get_dummies(pd.Categorical(train_df["diagnosis"], categories=CLASSES)).to_numpy(dtype=float)

        def objective(flat):
            coef = flat.reshape(design.shape[1], len(CLASSES))
            logits = design @ coef
            loss = weights @ (logsumexp(logits, axis=1) - (logits * truth).sum(axis=1))
            grad = design.T @ ((softmax(logits, axis=1) - truth) * weights[:, None])
            grad[:-1] += coef[:-1]
            return loss + 0.5 * np.sum(coef[:-1] ** 2), grad.ravel()

        opt = minimize(objective, np.zeros(design.shape[1] * len(CLASSES)), jac=True, method="L-BFGS-B", options={"maxiter": 1000})
        if not opt.success:
            raise RuntimeError(opt.message)
        coef = opt.x.reshape(design.shape[1], len(CLASSES))

        conds = {
            "eyes_closed": source_pool[source_pool["test_fold"].eq(k)],
            "eyes_closed_matched": matched[matched["test_fold"].eq(k)],
            "photic": photo[photo["test_fold"].eq(k)],
        }
        for cond, sub in conds.items():
            x_te = feats[[row_pos[i] for i in sub.index]]
            logits = ((x_te - mean) / scale) @ coef[:-1] + coef[-1]
            prob = softmax(logits, axis=1)
            win = sub[LOSO_KEY].copy()
            win[CLASS_LIST] = prob
            if cond == "photic":
                win["nominal_hz"] = sub["nominal_hz"].to_numpy()
                agg_flat = aggregate_windows(win, equal_rate=False)
                agg_eq = aggregate_windows(win, equal_rate=True)
                preds.append(agg_flat.assign(arm="bandpower", condition="photic"))
                preds.append(agg_eq.assign(arm="bandpower", condition="photic_equal_rate"))
            else:
                agg = win.groupby(LOSO_KEY, sort=True)[CLASS_LIST].mean().reset_index()
                agg["windows"] = len(sub)
                agg["prediction"] = CLASSES[agg[CLASS_LIST].to_numpy().argmax(axis=1)]
                preds.append(agg.assign(arm="bandpower", condition=cond))
    return pd.concat(preds, ignore_index=True)


def build_fixed_weight_ensemble(arms_ec_dfs, names, label, *, space="prob"):
    """Combine base eyes_closed predictions with fixed equal weights (zero cross-participant fit)."""
    base = arms_ec_dfs[names[0]].sort_values(LOSO_KEY).reset_index(drop=True)
    if not base.set_index(LOSO_KEY).index.is_unique:
        raise ValueError(f"build_fixed_weight_ensemble({label}): duplicate keys in {names[0]}")
    probs_list = []
    for n in names:
        other = arms_ec_dfs[n].sort_values(LOSO_KEY).reset_index(drop=True)
        assert_identical_keys(base, other, LOSO_KEY, f"build_fixed_weight_ensemble({label}:{n})")
        pd.testing.assert_frame_equal(base[LOSO_KEY], other[LOSO_KEY])
        probs_list.append(other[CLASS_LIST].to_numpy(dtype=float))
    if space == "prob":
        ens = np.mean(probs_list, axis=0)
    elif space == "logodds":
        log_avg = np.mean([np.log(p.clip(1e-6)) for p in probs_list], axis=0)
        ens = softmax(log_avg, axis=1)
    else:
        raise ValueError(f"Unknown ensemble space: {space}")
    out_df = base[LOSO_KEY].copy()
    out_df[CLASS_LIST] = ens
    out_df["prediction"] = CLASSES[ens.argmax(axis=1)]
    out_df["windows"] = base["windows"].to_numpy()
    out_df["arm"] = label
    out_df["condition"] = "eyes_closed"
    return out_df


def predict_models_cached(torch, models, cache_t, rows, device):
    """Evaluate ensembled models directly from GPU/RAM resident tensor cache."""
    for m in models:
        m.eval()
    probs = []
    idx_all = torch.as_tensor(rows.index.to_numpy(), dtype=torch.long, device=device)
    with torch.inference_mode():
        for start in range(0, len(idx_all), BATCH):
            x = cache_t[idx_all[start : start + BATCH]]
            avg_prob = sum(m(x).softmax(dim=1) for m in models) / float(len(models))
            probs.append(avg_prob.cpu().numpy())
    frame = rows[LOSO_KEY].copy()
    frame[CLASS_LIST] = np.concatenate(probs)
    agg = frame.groupby(LOSO_KEY, sort=True)[CLASS_LIST].mean().reset_index()
    agg["prediction"] = CLASSES[agg[CLASS_LIST].to_numpy().argmax(axis=1)]
    agg["windows"] = agg["subject"].map(rows["subject"].value_counts())
    return agg, frame


def apply_swa_average(torch, model, swa_accum, swa_count):
    """Load accumulated SWA average parameters into model cleanly (all layers use GroupNorm/LayerNorm)."""
    if swa_accum is None or swa_count == 0:
        return
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.data.copy_(swa_accum[name] / float(swa_count))


def train_spectral_paired_seed(
    torch, cache_t, labels_t, source, target, ch_prior, *,
    epochs, swa_start, ref_epochs, device, seed, emg_robust, lr=5e-4, emg_cons_weight=0.5,
):
    """Fit one LOSO seed of paired resting-to-photic distillation with fixed CosineLR + SWA."""
    F = torch.nn.functional
    assert set(target["subject"]) == set(source["subject"])

    # Step 1: fit source-only resting reference on dev resting EEG
    torch.manual_seed(seed + 50000)
    ref_rng = np.random.default_rng(seed + 50000)
    ref_model = make_dual_model(torch, mode="source_only", two_head=False).to(device)
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=lr, weight_decay=2e-2)
    ref_sched = torch.optim.lr_scheduler.CosineAnnealingLR(ref_opt, T_max=max(ref_epochs, 1), eta_min=lr * 0.1)
    weights = class_weights(torch, source, device, True)
    source_groups = [g.index.to_numpy() for _, g in source.groupby("subject")]
    target_groups = [g.index.to_numpy() for _, g in target.groupby("subject")]

    for _ in range(ref_epochs):
        ref_model.train()
        src_t = torch.as_tensor(sample_per_person(source_groups, ref_rng, PER_PERSON), dtype=torch.long, device=device)
        for start in range(0, len(src_t), BATCH):
            a = src_t[start : start + BATCH]
            x_raw = cache_t[a]
            truth = labels_t[a]
            if emg_robust:
                xc = augment_eeg(torch, x_raw)
                xe = augment_lateral_emg(torch, augment_eeg(torch, x_raw), ch_prior, mode="add", p=0.65)
                zc, ze = ref_model.encode(xc), ref_model.encode(xe)
                lc, le = ref_model.diagnosis(zc), ref_model.diagnosis(ze)
                s_loss = 0.5 * (
                    F.cross_entropy(lc, truth, weight=weights, label_smoothing=0.05)
                    + F.cross_entropy(le, truth, weight=weights, label_smoothing=0.05)
                )
                lpc, lpe = lc.log_softmax(dim=1), le.log_softmax(dim=1)
                kl_sym = 0.5 * (
                    F.kl_div(lpe, lpc.exp().detach(), reduction="batchmean")
                    + F.kl_div(lpc, lpe.exp().detach(), reduction="batchmean")
                )
                feat_cons = (1.0 - (F.normalize(zc, dim=-1) * F.normalize(ze, dim=-1)).sum(dim=-1)).mean()
                loss = s_loss + emg_cons_weight * (kl_sym + 0.25 * feat_cons)
            else:
                xs = augment_eeg(torch, x_raw)
                loss = F.cross_entropy(ref_model(xs), truth, weight=weights, label_smoothing=0.05)
            ref_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ref_model.parameters(), max_norm=5.0)
            ref_opt.step()
        ref_sched.step()

    rest_probs, _ = predict_models_cached(torch, [ref_model], cache_t, source, device)
    soft_np = np.zeros((len(labels_t), len(CLASSES)), dtype=np.float32)
    soft_np[target.index] = rest_probs.set_index("subject").loc[target["subject"], CLASS_LIST].to_numpy()
    soft_t = torch.as_tensor(soft_np, device=device)
    del ref_model, ref_opt, ref_sched

    # Step 2: paired distillation training with fixed SWA
    torch.manual_seed(seed)
    src_rng = np.random.default_rng(seed)
    tgt_rng = np.random.default_rng(seed + 10000)
    model = make_dual_model(torch, mode="paired_distill", two_head=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)

    swa_accum = None
    swa_count = 0
    for ep in range(epochs):
        model.train()
        src_np = sample_per_person(source_groups, src_rng, PER_PERSON)
        tgt_np = sample_target_matched(target_groups, len(src_np), tgt_rng, PER_PERSON)
        src_t = torch.as_tensor(src_np, dtype=torch.long, device=device)
        tgt_t = torch.as_tensor(tgt_np, dtype=torch.long, device=device)

        for start in range(0, len(src_t), BATCH):
            a = src_t[start : start + BATCH]
            b = tgt_t[start : start + BATCH]
            x_raw = cache_t[a]
            truth = labels_t[a]
            if emg_robust:
                xc = augment_eeg(torch, x_raw)
                xe = augment_lateral_emg(torch, augment_eeg(torch, x_raw), ch_prior, mode="add", p=0.65)
                zc, ze = model.encode(xc), model.encode(xe)
                lc, le = model.diagnosis(zc), model.diagnosis(ze)
                s_loss = 0.5 * (
                    F.cross_entropy(lc, truth, weight=weights, label_smoothing=0.05)
                    + F.cross_entropy(le, truth, weight=weights, label_smoothing=0.05)
                )
                lpc, lpe = lc.log_softmax(dim=1), le.log_softmax(dim=1)
                kl_sym = 0.5 * (
                    F.kl_div(lpe, lpc.exp().detach(), reduction="batchmean")
                    + F.kl_div(lpc, lpe.exp().detach(), reduction="batchmean")
                )
                feat_cons = (1.0 - (F.normalize(zc, dim=-1) * F.normalize(ze, dim=-1)).sum(dim=-1)).mean()
                xt = augment_lateral_emg(torch, augment_eeg(torch, cache_t[b]), ch_prior, mode="jitter", p=0.60)
                distill = F.kl_div(model(xt).log_softmax(dim=1), soft_t[b], reduction="batchmean")
                loss = s_loss + emg_cons_weight * (kl_sym + 0.25 * feat_cons) + distill
            else:
                s_loss = F.cross_entropy(model(augment_eeg(torch, x_raw)), truth, weight=weights, label_smoothing=0.05)
                xt = augment_eeg(torch, cache_t[b])
                distill = F.kl_div(model(xt).log_softmax(dim=1), soft_t[b], reduction="batchmean")
                loss = s_loss + distill

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

        sched.step()
        if (ep + 1) >= swa_start:
            swa_count += 1
            if swa_accum is None:
                swa_accum = {n: p.data.detach().clone() for n, p in model.named_parameters()}
            else:
                for n, p in model.named_parameters():
                    swa_accum[n].add_(p.data.detach())

    apply_swa_average(torch, model, swa_accum, swa_count)
    return model


def train_spectral_source_seed(torch, cache_t, labels_t, source, *, epochs, swa_start, device, seed, lr=5e-4):
    """Fit one LOSO seed of source-only spectral-temporal model (87-cohort source) with fixed SWA."""
    F = torch.nn.functional
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_dual_model(torch, mode="source_only", two_head=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)
    weights = class_weights(torch, source, device, True)
    source_groups = [g.index.to_numpy() for _, g in source.groupby("subject")]

    swa_accum = None
    swa_count = 0
    for ep in range(epochs):
        model.train()
        src_t = torch.as_tensor(sample_per_person(source_groups, rng, PER_PERSON), dtype=torch.long, device=device)
        for start in range(0, len(src_t), BATCH):
            a = src_t[start : start + BATCH]
            loss = F.cross_entropy(model(augment_eeg(torch, cache_t[a])), labels_t[a], weight=weights, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
        sched.step()
        if (ep + 1) >= swa_start:
            swa_count += 1
            if swa_accum is None:
                swa_accum = {n: p.data.detach().clone() for n, p in model.named_parameters()}
            else:
                for n, p in model.named_parameters():
                    swa_accum[n].add_(p.data.detach())

    apply_swa_average(torch, model, swa_accum, swa_count)
    return model


def train_connectivity_cdan_seed(
    torch, cache_t, labels_t, source, target, *, epochs, swa_start, device, seed, lr=5e-4,
):
    """Fit one LOSO seed of harmonic-clean Connectivity CDAN (87-cohort source) with fixed SWA."""
    F = torch.nn.functional
    torch.manual_seed(seed)
    src_rng = np.random.default_rng(seed)
    tgt_rng = np.random.default_rng(seed + 10000)
    model = make_connectivity_cdan_model(torch, mode="cdan").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)
    weights = class_weights(torch, source, device, True)
    counts = source.drop_duplicates("subject")["diagnosis"].value_counts().reindex(CLASSES, fill_value=0)
    source_prior = torch.tensor((counts.to_numpy() / max(counts.sum(), 1)), dtype=torch.float32, device=device)
    freqs = torch.fft.rfftfreq(N_TIME, d=1.0 / FS, device=device)
    alpha_mask = ((freqs >= 7.5) & (freqs <= 13.0)).to(torch.float32)

    source_groups = [g.index.to_numpy() for _, g in source.groupby("subject")]
    target_groups = [g.index.to_numpy() for _, g in target.groupby("subject")]
    swa_accum = None
    swa_count = 0

    for ep in range(epochs):
        model.train()
        src_np = sample_per_person(source_groups, src_rng, SRC_PER_PERSON)
        tgt_np = sample_target_matched(target_groups, len(src_np), tgt_rng, TGT_PER_PERSON)
        src_t = torch.as_tensor(src_np, dtype=torch.long, device=device)
        tgt_t = torch.as_tensor(tgt_np, dtype=torch.long, device=device)
        batches = (len(src_t) + BATCH - 1) // BATCH

        for step, start in enumerate(range(0, len(src_t), BATCH)):
            a = src_t[start : start + BATCH]
            b = tgt_t[start : start + BATCH]
            n = len(a)
            progress = (ep * batches + step) / max(epochs * batches - 1, 1)
            strength = float(2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0)

            xs = augment_domain_eeg(torch, cache_t[a], is_source=True, alpha_sim_prob=0.5, alpha_freqs_mask=alpha_mask)
            xt = augment_domain_eeg(torch, cache_t[b], is_source=False, alpha_sim_prob=0.0)
            z = model.encode(torch.cat([xs, xt], dim=0))
            logits = model.diagnosis(z)
            probs = torch.softmax(logits, dim=-1)

            s_loss = F.cross_entropy(logits[:n], labels_t[a], weight=weights, label_smoothing=0.05)
            z_rev = z.detach() - strength * (z - z.detach())
            p_det = probs.detach()
            dom_in = (z_rev.unsqueeze(2) * p_det.unsqueeze(1)).reshape(2 * n, -1)
            dom_logits = model.domain(dom_in)
            dom_ids = torch.arange(2, device=device).repeat_interleave(n)
            ent_w = 1.0 + torch.exp(-entropy_vec(torch, p_det))
            ws = ent_w[:n] / ent_w[:n].mean().clamp_min(1e-6)
            wt = ent_w[n:] / ent_w[n:].mean().clamp_min(1e-6)
            d_loss = (F.cross_entropy(dom_logits, dom_ids, reduction="none") * torch.cat([ws, wt], dim=0)).mean()
            c_loss = coral_loss(torch, z[:n], z[n:])
            pt = probs[n:]
            p_mean = pt.mean(dim=0)
            div_kl = (p_mean * (torch.log(p_mean.clamp_min(1e-8)) - torch.log(source_prior.clamp_min(1e-8)))).sum()
            i_loss = 0.5 * entropy_vec(torch, pt).mean() + 1.0 * div_kl

            loss = s_loss + 0.5 * d_loss + (strength * 50.0) * c_loss + (strength * 0.08) * i_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

        sched.step()
        if (ep + 1) >= swa_start:
            swa_count += 1
            if swa_accum is None:
                swa_accum = {n: p.data.detach().clone() for n, p in model.named_parameters()}
            else:
                for n, p in model.named_parameters():
                    swa_accum[n].add_(p.data.detach())

    apply_swa_average(torch, model, swa_accum, swa_count)
    return model


def run_single_fold_arm(
    torch, arm_name, outer_fold, cache_t, labels_t, ch_prior,
    all_rest, paired_rest, photo, matched, args, device, out_dir,
):
    """Run all seeds of one (arm, LOSO fold) and persist fold predictions + omission checks."""
    fstart = time.perf_counter()
    is_extra87 = arm_name in ("spectral_source_extra87", "connectivity_cdan_extra87")
    dev_rest = all_rest[all_rest["test_fold"].ne(outer_fold)] if is_extra87 else paired_rest[paired_rest["test_fold"].ne(outer_fold)]
    dev_photo = photo[photo["test_fold"].ne(outer_fold)]

    # Verify strict LOSO disjointness against held-out fold subject
    te_rest = paired_rest[paired_rest["test_fold"].eq(outer_fold)]
    held_sids = set(te_rest["subject"])
    assert len(held_sids) == 1
    assert held_sids.isdisjoint(set(dev_rest["subject"]))
    assert held_sids.isdisjoint(set(dev_photo["subject"]))

    n_seeds = 1 if args.smoke else args.seeds
    ref_ep = 1 if args.smoke else args.ref_epochs
    if arm_name == "connectivity_cdan_extra87":
        ep = 2 if args.smoke else args.conn_epochs
        swa_start = 2 if args.smoke else args.conn_swa_start
    else:
        ep = 2 if args.smoke else args.spectral_epochs
        swa_start = 2 if args.smoke else args.spectral_swa_start

    seed_models = []
    state_bundle = {}
    for s_idx in range(n_seeds):
        seed_val = SEED + outer_fold * 100 + s_idx
        if arm_name in ("spectral_paired_distill", "spectral_emg_robust"):
            m = train_spectral_paired_seed(
                torch, cache_t, labels_t, dev_rest, dev_photo, ch_prior,
                epochs=ep, swa_start=swa_start, ref_epochs=ref_ep, device=device, seed=seed_val,
                emg_robust=(arm_name == "spectral_emg_robust"), lr=args.lr, emg_cons_weight=args.emg_cons_weight,
            )
        elif arm_name == "spectral_source_extra87":
            m = train_spectral_source_seed(
                torch, cache_t, labels_t, dev_rest, epochs=ep, swa_start=swa_start, device=device, seed=seed_val, lr=args.lr,
            )
        elif arm_name == "connectivity_cdan_extra87":
            m = train_connectivity_cdan_seed(
                torch, cache_t, labels_t, dev_rest, dev_photo, epochs=ep, swa_start=swa_start, device=device, seed=seed_val, lr=args.lr,
            )
        else:
            raise ValueError(f"Unknown neural arm: {arm_name}")
        seed_models.append(m)
        state_bundle[f"seed_{s_idx}"] = {k: v.cpu() for k, v in m.state_dict().items()}

    if args.save_checkpoints:
        ckpt_dir = out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(state_bundle, ckpt_dir / f"{arm_name}_fold_{outer_fold:02d}.pt")

    pred_rows = []
    win_save = None
    omission_rows = []
    stability_rows = []
    conditions = {
        "eyes_closed": te_rest,
        "eyes_closed_matched": matched[matched["test_fold"].eq(outer_fold)],
        "photic": photo[photo["test_fold"].eq(outer_fold)],
    }
    for cond, rows in conditions.items():
        pred, win_probs = predict_models_cached(torch, seed_models, cache_t, rows, device)
        pred_rows.append(pred.assign(arm=arm_name, condition=cond))
        if cond == "photic":
            win_save = win_probs.copy()
            win_save["nominal_hz"] = rows["nominal_hz"].to_numpy()
            win_save["start_sample"] = rows["start_sample"].to_numpy()
            win_save["end_sample"] = rows["end_sample"].to_numpy()
            win_save["arm"] = arm_name
            pooled = aggregate_windows(win_save, equal_rate=True)
            pred_rows.append(pooled.assign(arm=arm_name, condition="photic_equal_rate"))
            for sid, g in rows.groupby("subject"):
                prob = win_probs.loc[win_probs["subject"] == sid, CLASS_LIST].to_numpy(dtype=float)
                hz_arr = g["nominal_hz"].to_numpy()
                orig_flat = CLASSES[prob.mean(axis=0).argmax()]
                rate_means = [prob[hz_arr == r].mean(axis=0) for r in np.unique(hz_arr)]
                orig_eq = CLASSES[np.mean(rate_means, axis=0).argmax()]
                altered_flat = omissions(prob)
                altered_eq = equal_rate_omissions(prob, hz_arr)
                flips_flat = 0
                flips_eq = 0
                for row, nf, ne in zip(g.itertuples(), altered_flat, altered_eq):
                    flips_flat += int(nf != orig_flat)
                    flips_eq += int(ne != orig_eq)
                    omission_rows.append(dict(
                        arm=arm_name, subject=sid, fold=outer_fold, diagnosis=row.diagnosis,
                        start_sample=row.start_sample, end_sample=row.end_sample,
                        nominal_hz=row.nominal_hz,
                        prediction_flat=orig_flat, after_omission_flat=nf, changed_flat=nf != orig_flat,
                        prediction_equal_rate=orig_eq, after_omission_equal_rate=ne, changed_equal_rate=ne != orig_eq,
                    ))
                stability_rows.append(dict(
                    arm=arm_name,
                    subject=sid,
                    diagnosis=g["diagnosis"].iloc[0],
                    windows=len(g),
                    rates=int(np.unique(hz_arr).size),
                    eligible=len(g) > 1,
                    omissions=len(altered_flat),
                    flips_flat=flips_flat if len(g) > 1 else np.nan,
                    flips_equal_rate=flips_eq if len(g) > 1 else np.nan,
                ))

    elapsed = time.perf_counter() - fstart
    fold_meta = dict(arm=arm_name, outer=outer_fold, subject=next(iter(held_sids)), epochs=ep, swa_start=swa_start, seeds=n_seeds, elapsed_seconds=elapsed)
    om_df = pd.DataFrame(omission_rows, columns=OMISSION_COLS)
    stab_df = pd.DataFrame(stability_rows, columns=STABILITY_COLS)
    return pd.concat(pred_rows, ignore_index=True), win_save, om_df, stab_df, fold_meta


def run_worker_mode(args, all_data, paired_rest, photo, matched, subjects_73, channels):
    """Execute assigned (arm, fold) subset inside a worker process sharing prebuilt binary cache."""
    import torch

    device = torch.device(args.device)
    if args.device == "cpu" and args.worker_threads > 0:
        torch.set_num_threads(args.worker_threads)
    cache_mm = np.memmap(args.cache_bin, mode="r", dtype="float32", shape=(len(all_data), N_CH, N_TIME))
    try:
        buf = np.array(cache_mm, copy=True)
        cache_t = torch.from_numpy(buf).to(device)
        del buf
    finally:
        close_memmap(cache_mm)

    labels_np = pd.Categorical(all_data["diagnosis"], categories=CLASSES).codes.astype("int64")
    labels_np[all_data["dataset"].eq(PHOTO).to_numpy()] = -1
    labels_t = torch.as_tensor(labels_np, dtype=torch.long, device=device)
    ch_prior = build_lateral_profile(torch, channels, device)
    all_rest = all_data[all_data["dataset"].eq(REST)]

    worker_out = Path(args.worker_out)
    folds = [int(x) for x in args.worker_folds.split(",") if x]
    arms = [x for x in args.worker_arm.split(",") if x]

    for arm_name in arms:
        for k in folds:
            tag = f"{arm_name}_fold_{k:02d}"
            done_flag = worker_out / "_shards" / f"{tag}.json"
            if done_flag.exists():
                continue
            pred_df, win_df, om_df, stab_df, meta = run_single_fold_arm(
                torch, arm_name, k, cache_t, labels_t, ch_prior,
                all_rest, paired_rest, photo, matched, args, device, worker_out,
            )
            shard_dir = worker_out / "_shards"
            shard_dir.mkdir(parents=True, exist_ok=True)
            pred_df.to_csv(shard_dir / f"{tag}_preds.csv", index=False)
            win_df.to_csv(shard_dir / f"{tag}_wins.csv", index=False)
            om_df.to_csv(shard_dir / f"{tag}_omissions.csv", index=False)
            stab_df.to_csv(shard_dir / f"{tag}_stability.csv", index=False)
            done_flag.write_text(json.dumps(meta), encoding="utf-8")
            print(f"[{arm_name}] LOSO fold {k:02d}/73 ({meta['subject']}) done in {meta['elapsed_seconds']:.1f}s", flush=True)


def smoke_folds_balanced(subjects_73, paired_rest, photo):
    """Select 3 balanced LOSO folds (1 AD, 1 FTD, 1 single-window HC) for zero-NaN empty-omission coverage."""
    diag_by_sub = paired_rest.drop_duplicates("subject").set_index("subject")["diagnosis"].to_dict()
    win_counts = photo.groupby("subject").size().to_dict()
    picked = []
    for cls in CLASS_LIST:
        if cls == "HC":
            one_win = [idx + 1 for idx, sid in enumerate(subjects_73) if diag_by_sub[sid] == cls and win_counts.get(sid, 0) == 1]
            if one_win:
                picked.append(one_win[0])
                continue
        cls_folds = [idx + 1 for idx, sid in enumerate(subjects_73) if diag_by_sub[sid] == cls][:1]
        picked.extend(cls_folds)
    return sorted(picked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--train", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=None, help="Parallel GPU worker subprocesses (default: 4 for CUDA train, 1 otherwise)")
    parser.add_argument("--arms", type=str, default=",".join(ALL_ARMS))
    parser.add_argument("--spectral-epochs", type=int, default=25)
    parser.add_argument("--spectral-swa-start", type=int, default=17)
    parser.add_argument("--conn-epochs", type=int, default=30)
    parser.add_argument("--conn-swa-start", type=int, default=21)
    parser.add_argument("--ref-epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--emg-cons-weight", type=float, default=0.5)
    parser.add_argument("--no-save-checkpoints", dest="save_checkpoints", action="store_false")
    parser.add_argument("--resume", type=str, default=None, help="Existing output directory to resume incomplete shards")
    # Internal worker orchestration flags
    parser.add_argument("--worker-out", type=str, default=None)
    parser.add_argument("--cache-bin", type=str, default=None)
    parser.add_argument("--worker-folds", type=str, default=None)
    parser.add_argument("--worker-arm", type=str, default=None)
    parser.add_argument("--worker-threads", type=int, default=0)
    args = parser.parse_args()

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the active Python environment")

    requested_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = set(requested_arms) - set(ALL_ARMS)
    if unknown:
        raise ValueError(f"Unknown arms: {sorted(unknown)}")

    all_data, paired_rest, photo, matched, extra, subjects_73 = prepare_loso_dataset(extra_rest=True)

    # Worker subprocess branch
    if args.worker_out is not None:
        from train_source_cnn import read_signal
        recs = pd.read_csv(ROOT / "baseline_inputs/recordings.csv").query("source=='raw'")
        _, _, channels = read_signal(recs.iloc[0])
        run_worker_mode(args, all_data, paired_rest, photo, matched, subjects_73, channels)
        return

    loso_folds = smoke_folds_balanced(subjects_73, paired_rest, photo) if args.smoke else list(range(1, len(subjects_73) + 1))
    n_workers = args.workers if args.workers is not None else (1 if (args.smoke or args.device == "cpu") else 4)
    n_workers = max(1, min(n_workers, len(loso_folds)))
    mode_tag = "smoke" if args.smoke else "full"
    neural_arms = [a for a in requested_arms if a in ALL_NEURAL_ARMS]

    print(
        f"Validated 73-fold LOSO across {len(subjects_73)} paired + {extra['subject'].nunique()} extra rest subjects "
        f"({len(all_data)} total windows, {len(photo)} packed photic, {len(matched)} matched rest) | "
        f"folds={len(loso_folds)}, arms={requested_arms}, workers={n_workers}.",
        flush=True,
    )

    start = time.perf_counter()
    if args.resume is not None:
        out = Path(args.resume)
        out.mkdir(parents=True, exist_ok=True)
    else:
        out = OUTPUTS / "loso_comparison" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + mode_tag)
        out.mkdir(parents=True)
    print(out, flush=True)

    raw_hashes = verify_raw(all_data)
    resume_cfg = dict(
        script_sha256=checksum(Path(__file__)),
        mode=mode_tag,
        arms=requested_arms,
        loso_folds=loso_folds,
        seeds=1 if args.smoke else args.seeds,
        spectral_epochs=2 if args.smoke else args.spectral_epochs,
        spectral_swa_start=2 if args.smoke else args.spectral_swa_start,
        conn_epochs=2 if args.smoke else args.conn_epochs,
        conn_swa_start=2 if args.smoke else args.conn_swa_start,
        ref_epochs=1 if args.smoke else args.ref_epochs,
        lr=float(args.lr),
        emg_cons_weight=float(args.emg_cons_weight),
        save_checkpoints=bool(args.save_checkpoints),
        raw_sha256=raw_hashes,
    )
    resume_cfg_path = out / "_resume_config.json"
    if args.resume is not None:
        if not resume_cfg_path.exists():
            raise ValueError(f"--resume requires matching {resume_cfg_path}, which does not exist")
        prev_cfg = json.loads(resume_cfg_path.read_text(encoding="utf-8"))
        mismatches = [k for k in resume_cfg if prev_cfg.get(k) != resume_cfg[k]]
        if mismatches:
            raise ValueError(f"--resume configuration mismatch on keys: {mismatches}")
    else:
        resume_cfg_path.write_text(json.dumps(resume_cfg, indent=2), encoding="utf-8")

    all_rest = all_data[all_data["dataset"].eq(REST)]
    pred_frames = []
    win_frames = []
    omission_frames = []
    stability_frames = []
    fold_metas = []

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache_path = Path(tmp) / "windows.bin"
        cache_mm, channels = build_cache(all_data, cache_path)
        try:
            shard_dir = out / "_shards"
            shard_dir.mkdir(parents=True, exist_ok=True)
            if "bandpower" in requested_arms:
                bp_cache_csv = shard_dir / "bandpower_preds.csv"
                if args.resume is not None and bp_cache_csv.exists():
                    bp_preds = pd.read_csv(bp_cache_csv)
                    print("[bandpower] Loaded cached LOSO predictions from resume dir", flush=True)
                else:
                    t_bp = time.perf_counter()
                    bp_preds = run_bandpower_loso(cache_mm, all_rest, photo, matched, loso_folds)
                    bp_preds.to_csv(bp_cache_csv, index=False)
                    print(f"[bandpower] Completed {len(loso_folds)} LOSO folds in {time.perf_counter() - t_bp:.1f}s", flush=True)
                pred_frames.append(bp_preds)

            if neural_arms:
                if n_workers == 1:
                    device = torch.device(args.device)
                    buf = np.array(cache_mm, copy=True)
                    cache_t = torch.from_numpy(buf).to(device)
                    del buf
                    labels_np = pd.Categorical(all_data["diagnosis"], categories=CLASSES).codes.astype("int64")
                    labels_np[all_data["dataset"].eq(PHOTO).to_numpy()] = -1
                    labels_t = torch.as_tensor(labels_np, dtype=torch.long, device=device)
                    ch_prior = build_lateral_profile(torch, channels, device)

                    for arm_name in neural_arms:
                        for k in loso_folds:
                            tag = f"{arm_name}_fold_{k:02d}"
                            done_flag = shard_dir / f"{tag}.json"
                            if args.resume is not None and done_flag.exists():
                                pred_frames.append(pd.read_csv(shard_dir / f"{tag}_preds.csv"))
                                win_frames.append(pd.read_csv(shard_dir / f"{tag}_wins.csv"))
                                omission_frames.append(pd.read_csv(shard_dir / f"{tag}_omissions.csv"))
                                stability_frames.append(pd.read_csv(shard_dir / f"{tag}_stability.csv"))
                                fold_metas.append(json.loads(done_flag.read_text(encoding="utf-8")))
                                continue
                            p_df, w_df, o_df, s_df, meta = run_single_fold_arm(
                                torch, arm_name, k, cache_t, labels_t, ch_prior,
                                all_rest, paired_rest, photo, matched, args, device, out,
                            )
                            p_df.to_csv(shard_dir / f"{tag}_preds.csv", index=False)
                            w_df.to_csv(shard_dir / f"{tag}_wins.csv", index=False)
                            o_df.to_csv(shard_dir / f"{tag}_omissions.csv", index=False)
                            s_df.to_csv(shard_dir / f"{tag}_stability.csv", index=False)
                            done_flag.write_text(json.dumps(meta), encoding="utf-8")
                            pred_frames.append(p_df)
                            win_frames.append(w_df)
                            omission_frames.append(o_df)
                            stability_frames.append(s_df)
                            fold_metas.append(meta)
                            print(f"[{arm_name}] LOSO fold {k:02d}/{len(subjects_73)} ({meta['subject']}) done in {meta['elapsed_seconds']:.1f}s", flush=True)
                    del cache_t
                else:
                    # Flush mmap cleanly on disk and shard across parallel subprocess workers
                    cache_mm.flush()
                    shards = [loso_folds[i::n_workers] for i in range(n_workers)]
                    procs = []
                    cpu_threads = max(1, (os.cpu_count() or 4) // n_workers) if args.device == "cpu" else 0
                    base_cmd = [
                        sys.executable, str(Path(__file__).resolve()),
                        "--smoke" if args.smoke else "--train",
                        "--device", args.device,
                        "--seeds", str(args.seeds),
                        "--spectral-epochs", str(args.spectral_epochs),
                        "--spectral-swa-start", str(args.spectral_swa_start),
                        "--conn-epochs", str(args.conn_epochs),
                        "--conn-swa-start", str(args.conn_swa_start),
                        "--ref-epochs", str(args.ref_epochs),
                        "--lr", str(args.lr),
                        "--emg-cons-weight", str(args.emg_cons_weight),
                        "--worker-out", str(out),
                        "--cache-bin", str(cache_path),
                        "--worker-arm", ",".join(neural_arms),
                        "--worker-threads", str(cpu_threads),
                    ]
                    if not args.save_checkpoints:
                        base_cmd.append("--no-save-checkpoints")
                    for shard in shards:
                        if not shard:
                            continue
                        cmd = [*base_cmd, "--worker-folds", ",".join(str(x) for x in shard)]
                        procs.append(subprocess.Popen(cmd))
                    for p in procs:
                        rc = p.wait()
                        if rc != 0:
                            for q in procs:
                                if q.poll() is None:
                                    q.terminate()
                            raise RuntimeError(f"LOSO worker exited with code {rc}")

                    for arm_name in neural_arms:
                        for k in loso_folds:
                            tag = f"{arm_name}_fold_{k:02d}"
                            pred_frames.append(pd.read_csv(shard_dir / f"{tag}_preds.csv"))
                            win_frames.append(pd.read_csv(shard_dir / f"{tag}_wins.csv"))
                            omission_frames.append(pd.read_csv(shard_dir / f"{tag}_omissions.csv"))
                            stability_frames.append(pd.read_csv(shard_dir / f"{tag}_stability.csv"))
                            fold_metas.append(json.loads((shard_dir / f"{tag}.json").read_text(encoding="utf-8")))
        finally:
            close_memmap(cache_mm)

    pred_df = pd.concat(pred_frames, ignore_index=True)

    # Fixed equal-weight resting ensembles (0 learned cross-participant parameters -> strictly disjoint LOSO)
    ec_arms = {
        arm: g.copy()
        for arm, g in pred_df[pred_df["condition"] == "eyes_closed"].groupby("arm")
    }
    stack_dfs = []
    if {"connectivity_cdan_extra87", "bandpower"} <= set(ec_arms):
        stack_dfs.append(
            build_fixed_weight_ensemble(ec_arms, ["connectivity_cdan_extra87", "bandpower"], "rest_equal_prob_conn_bp", space="prob")
        )
        stack_dfs.append(
            build_fixed_weight_ensemble(ec_arms, ["connectivity_cdan_extra87", "bandpower"], "rest_equal_logodds_conn_bp", space="logodds")
        )
    if {"connectivity_cdan_extra87", "bandpower", "spectral_source_extra87"} <= set(ec_arms):
        stack_dfs.append(
            build_fixed_weight_ensemble(
                ec_arms, ["connectivity_cdan_extra87", "bandpower", "spectral_source_extra87"],
                "rest_equal_prob_3models", space="prob",
            )
        )
    if stack_dfs:
        pred_df = pd.concat([pred_df, *stack_dfs], ignore_index=True)

    # Sort canonically and write primary prediction tables
    pred_df = pred_df.sort_values(["arm", "condition", *LOSO_KEY]).reset_index(drop=True)
    pred_df.to_csv(out / "participant_predictions.csv", index=False)
    if win_frames:
        pd.concat(win_frames, ignore_index=True).to_csv(out / "photic_window_predictions.csv", index=False)
    if omission_frames:
        om_all = pd.concat(omission_frames, ignore_index=True)
        om_all.to_csv(out / "window_omissions.csv", index=False)
    if stability_frames:
        stab = pd.concat(stability_frames, ignore_index=True).sort_values(["arm", "subject"]).reset_index(drop=True)
        stab.to_csv(out / "participant_stability.csv", index=False)

    # Summary metrics (3-class + full binary decomposition)
    metrics, full_decomp = [], []
    for (arm_name, cond), frame in pred_df.groupby(["arm", "condition"]):
        r = recalls(frame)
        metrics.append(dict(
            arm=arm_name, condition=cond, participants=len(frame),
            balanced_accuracy=float(r.mean()), **{f"recall_{c}": float(r[c]) for c in CLASSES},
        ))
        full_decomp.append(evaluate_full_decomposition(frame, arm_name, cond))

    met_df = pd.DataFrame(metrics).sort_values(["condition", "balanced_accuracy"], ascending=[True, False])
    decomp_df = pd.DataFrame(full_decomp).sort_values(["condition", "three_class_ba"], ascending=[True, False])
    met_df.to_csv(out / "metrics.csv", index=False)
    decomp_df.to_csv(out / "binary_and_multiclass_benchmarks.csv", index=False)
    if fold_metas:
        pd.DataFrame(fold_metas).to_csv(out / "fold_timings.csv", index=False)

    # Paired bootstrap comparisons (within LOSO + against 5-fold references)
    comparisons = {}
    eq_df = pred_df[pred_df["condition"] == "photic_equal_rate"]
    ec_df = pred_df[pred_df["condition"] == "eyes_closed"]
    for left, right, grp_df, label in [
        ("spectral_emg_robust", "spectral_paired_distill", eq_df, "loso_emg_robust_vs_paired_distill_photic"),
        ("spectral_emg_robust", "connectivity_cdan_extra87", eq_df, "loso_emg_robust_vs_conn_cdan_photic"),
        ("spectral_emg_robust", "bandpower", eq_df, "loso_emg_robust_vs_bandpower_photic"),
        ("rest_equal_prob_conn_bp", "connectivity_cdan_extra87", ec_df, "loso_rest_equal_prob_conn_bp_vs_conn_ec"),
        ("rest_equal_logodds_conn_bp", "connectivity_cdan_extra87", ec_df, "loso_rest_equal_logodds_conn_bp_vs_conn_ec"),
        ("rest_equal_prob_conn_bp", "bandpower", ec_df, "loso_rest_equal_prob_conn_bp_vs_bp_ec"),
        ("connectivity_cdan_extra87", "spectral_emg_robust", ec_df, "loso_conn_vs_emg_robust_ec"),
    ]:
        l_sub = grp_df[grp_df["arm"] == left]
        r_sub = grp_df[grp_df["arm"] == right]
        if len(l_sub) and len(r_sub):
            comparisons[label] = paired_bootstrap_by_subject(l_sub, r_sub)

    results_root = ROOT / "results"
    if (results_root / "spectral_paired_distill_matchedval_packed_emg_robust").exists():
        emg_5f_dir = sorted((results_root / "spectral_paired_distill_matchedval_packed_emg_robust").glob("*_full"))[-1]
        ref_emg_5f = pd.read_csv(emg_5f_dir / "participant_predictions.csv")
        l_ph = eq_df[eq_df["arm"] == "spectral_emg_robust"]
        if len(l_ph):
            r_ph = ref_emg_5f[ref_emg_5f["condition"] == "photic_equal_rate"]
            r_ph = r_ph[r_ph["subject"].isin(l_ph["subject"])]
            comparisons["loso_emg_robust_vs_5fold_emg_robust_photic"] = paired_bootstrap_by_subject(l_ph, r_ph)

    if (results_root / "connectivity_cdan_extra87").exists():
        conn_5f_dir = sorted((results_root / "connectivity_cdan_extra87").glob("*_full"))[-1]
        ref_conn_5f = pd.read_csv(conn_5f_dir / "participant_predictions.csv")
        l_ec = ec_df[ec_df["arm"] == "connectivity_cdan_extra87"]
        if len(l_ec):
            r_ec = ref_conn_5f[ref_conn_5f["condition"] == "eyes_closed"]
            r_ec = r_ec[r_ec["subject"].isin(l_ec["subject"])]
            comparisons["loso_conn_extra87_vs_5fold_conn_extra87_ec"] = paired_bootstrap_by_subject(l_ec, r_ec)

    (out / "comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")

    device_arg = torch.device(args.device)
    ensemble_arms = [
        name for name in ("rest_equal_prob_conn_bp", "rest_equal_logodds_conn_bp", "rest_equal_prob_3models")
        if name in pred_df["arm"].unique()
    ]
    record = dict(
        mode=mode_tag,
        analysis_type="LOSO sensitivity analysis (differs from canonical 5-fold CV in partition, 5 vs 3 seeds, and fixed SWA schedule without inner validation loops)",
        evaluation_protocol="73-fold Leave-One-Subject-Out (LOSO) with fixed CosineAnnealingLR + SWA (strictly participant-disjoint)",
        ensemble_rule="Fixed equal weights (0 cross-participant fitted stacking weights)",
        arms=requested_arms + ensemble_arms,
        folds_completed=len(loso_folds),
        refit_seeds=1 if args.smoke else args.seeds,
        workers=n_workers,
        spectral_epochs=2 if args.smoke else args.spectral_epochs,
        spectral_swa_start=2 if args.smoke else args.spectral_swa_start,
        conn_epochs=2 if args.smoke else args.conn_epochs,
        conn_swa_start=2 if args.smoke else args.conn_swa_start,
        ref_epochs=1 if args.smoke else args.ref_epochs,
        learning_rate=args.lr,
        emg_consistency_weight=args.emg_cons_weight,
        elapsed_seconds=time.perf_counter() - start,
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device_arg) if device_arg.type == "cuda" else str(device_arg),
        raw_sha256=raw_hashes,
        file_sha256={
            str(p): checksum(ROOT / p)
            for p in [*FILES, Path("scripts/train_spectral_cdan.py"), Path("scripts/train_connectivity_cdan.py"),
                      Path("scripts/run_emg_robust_distillation.py"), Path("scripts/run_loso_comparison.py")]
        },
    )
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    if resume_cfg_path.exists():
        resume_cfg_path.unlink()

    print("\n=== 73-Fold LOSO Metrics ===")
    print(met_df.to_string(index=False))
    print("\n=== 3-Class & Binary Diagnostic Summary ===")
    print(decomp_df[["arm", "condition", "three_class_ba", "three_class_acc", "dem_vs_hc_ba", "dem_vs_hc_auc", "ad_vs_ftd_auc"]].round(4).to_string(index=False))
    print("\n=== Paired Bootstrap Comparisons ===")
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
