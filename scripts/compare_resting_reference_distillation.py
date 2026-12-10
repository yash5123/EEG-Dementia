"""Controlled 5-fold comparison: spectral vs connectivity+bandpower resting reference in the 63.49% EMG-robust photic pipeline."""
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
from scipy.optimize import minimize
from scipy.signal import periodogram
from scipy.special import logsumexp, softmax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_equal_rate_photic import KEY, aggregate_windows, paired_bootstrap_delta
from evaluate_frozen_photic import manifests
from run_emg_robust_distillation import augment_lateral_emg, build_lateral_profile
from train_bandpower_baseline import BANDS, CLASSES, FILES, OUTPUTS, PHOTO, REST, ROOT, checksum, inputs, verify_raw
from train_connectivity_cdan import fit_fold as fit_conn_fold
from train_dann import adaptation_rows
from train_source_cnn import BATCH, PER_PERSON, SEED, build_cache, class_weights, matched_rest, recalls
from train_spectral_cdan import (
    BAND_EDGES_HZ, FS, MAX_EPOCHS, augment_eeg, close_memmap, extra_resting_rows,
    make_dual_model, predict_models, sample_per_person, sample_target_matched, smooth_scores,
)

CLASS_LIST = CLASSES.tolist()
RESULTS = ROOT / "results"


def compute_rest_bandpower(cache, rest_indices):
    """Compute 95-dim 5-band log power indexed by cache row for resting EEG."""
    bp_map = {}
    for start in range(0, len(rest_indices), 256):
        batch_ids = rest_indices[start:start + 256]
        arr = np.asarray(cache[batch_ids], dtype=np.float64) * 20.0
        freqs, psd = periodogram(arr, fs=FS, window="hann", axis=-1)
        df = freqs[1] - freqs[0]
        pows = [
            psd[..., (freqs >= lo) & ((freqs <= hi) if hi == 45 else (freqs < hi))].sum(axis=-1) * df
            for lo, hi in BANDS
        ]
        mat = np.log(np.maximum(np.concatenate(pows, axis=1), 1e-12))
        if not np.isfinite(mat).all():
            raise ValueError("Non-finite bandpower features")
        for idx, vec in zip(batch_ids, mat):
            bp_map[int(idx)] = vec
    return bp_map


def fit_predict_bandpower(bp_map, train_rows, eval_rows, *, l2=1.0):
    """Fit participant-weighted L2 multinomial bandpower classifier strictly on train_rows."""
    X_tr = np.vstack([bp_map[int(i)] for i in train_rows.index])
    w = 1.0 / train_rows.groupby("subject")["subject"].transform("size").to_numpy(dtype=np.float64)
    mean = np.average(X_tr, axis=0, weights=w)
    scale = np.sqrt(np.average((X_tr - mean) ** 2, axis=0, weights=w))
    scale[scale < 1e-12] = 1.0
    design = np.column_stack(((X_tr - mean) / scale, np.ones(len(X_tr))))
    truth = pd.get_dummies(pd.Categorical(train_rows["diagnosis"], categories=CLASSES)).to_numpy(float)

    def objective(flat):
        coef = flat.reshape(design.shape[1], len(CLASSES))
        logits = design @ coef
        loss = w @ (logsumexp(logits, axis=1) - (logits * truth).sum(axis=1)) + 0.5 * l2 * np.sum(coef[:-1] ** 2)
        grad = design.T @ ((softmax(logits, axis=1) - truth) * w[:, None])
        grad[:-1] += l2 * coef[:-1]
        return loss, grad.ravel()

    opt = minimize(objective, np.zeros(design.shape[1] * len(CLASSES)), jac=True, method="L-BFGS-B", options={"maxiter": 1000})
    if not opt.success:
        raise RuntimeError(opt.message)
    coef = opt.x.reshape(design.shape[1], len(CLASSES))

    X_ev = np.vstack([bp_map[int(i)] for i in eval_rows.index])
    probs = softmax(((X_ev - mean) / scale) @ coef[:-1] + coef[-1], axis=1)
    df = eval_rows[KEY].copy().reset_index(drop=True)
    df[CLASS_LIST] = probs
    agg = df.groupby(KEY, sort=True)[CLASS_LIST].mean().reset_index()
    agg["prediction"] = CLASSES[agg[CLASS_LIST].to_numpy().argmax(axis=1)]
    return agg


def fit_balanced_multinomial_logit(X: np.ndarray, y_labels: np.ndarray, *, C: float = 0.2):
    """Pure-SciPy multinomial logistic regression with inverse-class balanced sample weights."""
    y_idx = pd.Categorical(y_labels, categories=CLASSES).codes
    counts = np.bincount(y_idx, minlength=len(CLASSES)).astype(np.float64)
    n = float(len(y_idx))
    cw = np.where(counts > 0, n / (len(CLASSES) * np.maximum(counts, 1.0)), 0.0)
    w = cw[y_idx]
    truth = np.eye(len(CLASSES), dtype=np.float64)[y_idx]
    design = np.column_stack((X, np.ones(len(X), dtype=np.float64)))
    l2 = 1.0 / float(C)

    def objective(flat):
        coef = flat.reshape(design.shape[1], len(CLASSES))
        logits = design @ coef
        loss = w @ (logsumexp(logits, axis=1) - (logits * truth).sum(axis=1)) + 0.5 * l2 * np.sum(coef[:-1] ** 2)
        grad = design.T @ ((softmax(logits, axis=1) - truth) * w[:, None])
        grad[:-1] += l2 * coef[:-1]
        return loss, grad.ravel()

    opt = minimize(objective, np.zeros(design.shape[1] * len(CLASSES)), jac=True, method="L-BFGS-B", options={"maxiter": 1000})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.reshape(design.shape[1], len(CLASSES))


def predict_logit(coef: np.ndarray, X: np.ndarray) -> np.ndarray:
    design = np.column_stack((X, np.ones(len(X), dtype=np.float64)))
    return softmax(design @ coef, axis=1)


def stack_two_oof_scipy(oof_conn_df: pd.DataFrame, oof_bp_df: pd.DataFrame, *, C: float = 0.2):
    """Cross-fit pure-SciPy balanced meta-stacker strictly across sub-folds inside the active training pool."""
    c_df = oof_conn_df.sort_values(KEY).reset_index(drop=True)
    b_df = oof_bp_df.sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(c_df[KEY], b_df[KEY])

    X = np.hstack([
        np.log(c_df[CLASS_LIST].to_numpy(float).clip(1e-6)),
        np.log(b_df[CLASS_LIST].to_numpy(float).clip(1e-6)),
    ])
    y = c_df["diagnosis"].to_numpy()
    folds = c_df["test_fold"].to_numpy()
    unique_f = sorted(c_df["test_fold"].unique())

    nested_probs = np.zeros((len(c_df), len(CLASSES)), dtype=np.float64)
    for sf in unique_f:
        tr, te = folds != sf, folds == sf
        coef = fit_balanced_multinomial_logit(X[tr], y[tr], C=C)
        nested_probs[te] = predict_logit(coef, X[te])

    coef_full = fit_balanced_multinomial_logit(X, y, C=C)
    out_df = c_df[KEY].copy()
    out_df[CLASS_LIST] = nested_probs
    out_df["prediction"] = CLASSES[nested_probs.argmax(axis=1)]
    return out_df, coef_full


def fit_spectral_source_model(torch, cache, source, labels, ch_prior, epochs, device, seed, *, lr=5e-4, emg_cons_weight=0.5):
    """Fit EMG-regularized resting spectral source-only model (shared 63.49% reference architecture)."""
    assert (labels[source.index] >= 0).all()
    torch.manual_seed(seed)
    source_rng = np.random.default_rng(seed)
    model = make_dual_model(torch, mode="source_only", two_head=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
    weights = class_weights(torch, source, device, True)
    source_groups = [g.index.to_numpy() for _, g in source.groupby("subject")]
    F = torch.nn.functional

    for _ in range(epochs):
        model.train()
        src = sample_per_person(source_groups, source_rng, PER_PERSON)
        for start in range(0, len(src), BATCH):
            a = src[start:start + BATCH]
            x_raw = torch.from_numpy(cache[a]).to(device)
            truth = torch.from_numpy(labels[a]).to(device)
            xs_clean = augment_eeg(torch, x_raw)
            xs_emg = augment_lateral_emg(torch, augment_eeg(torch, x_raw), ch_prior, mode="add", p=0.65)
            z_clean = model.encode(xs_clean)
            z_emg = model.encode(xs_emg)
            lc = model.diagnosis(z_clean)
            le = model.diagnosis(z_emg)
            s_loss = 0.5 * (
                F.cross_entropy(lc, truth, weight=weights, label_smoothing=0.05)
                + F.cross_entropy(le, truth, weight=weights, label_smoothing=0.05)
            )
            lpc, lpe = lc.log_softmax(dim=1), le.log_softmax(dim=1)
            kl_sym = 0.5 * (
                F.kl_div(lpe, lpc.exp().detach(), reduction="batchmean")
                + F.kl_div(lpc, lpe.exp().detach(), reduction="batchmean")
            )
            feat_cons = (1.0 - (F.normalize(z_clean, dim=-1) * F.normalize(z_emg, dim=-1)).sum(dim=-1)).mean()
            total = s_loss + emg_cons_weight * (kl_sym + 0.25 * feat_cons)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        scheduler.step()
    return model


def build_isolated_reference_pool(
    torch, pool_folds: tuple, paired_rest, all_rest, photo, bp_map, cache, labels, ch_prior, device,
    *, paired_subjects: set, ref_spec_epochs: int, ref_conn_epochs: int, src_pp_conn: int, tgt_pp_conn: int,
):
    """Generate both spectral and conn+bp OOF probabilities strictly within pool_folds."""
    pool_set = set(pool_folds)
    paired_pool = paired_rest[paired_rest["test_fold"].isin(pool_set)]
    pool_extra = all_rest[all_rest["test_fold"].isin(pool_set) | all_rest["test_fold"].eq(0)]

    oof_spec, oof_conn, oof_bp = [], [], []
    pool_seed = sum(int(f) * (10 ** idx) for idx, f in enumerate(pool_folds))
    for sub_f in pool_folds:
        sub_train_paired = paired_pool[paired_pool["test_fold"].ne(sub_f)]
        sub_train_extra = pool_extra[pool_extra["test_fold"].ne(sub_f)]
        sub_val = paired_pool[paired_pool["test_fold"].eq(sub_f)]
        assert set(sub_train_extra["subject"]).isdisjoint(sub_val["subject"])

        # Arm A: Spectral EMG-regularized resting source model trained on paired sub_train
        m_spec = fit_spectral_source_model(
            torch, cache, sub_train_paired, labels, ch_prior, ref_spec_epochs, device, SEED + 7000 + pool_seed + int(sub_f)
        )
        p_spec, _ = predict_models(torch, [m_spec], cache, sub_val, device)
        oof_spec.append(p_spec)

        # Arm B components: ConnectivityCDAN (extra87 resting + sub-train unlabeled photic) + BandpowerLogit
        sub_tgt = adaptation_rows(photo, sub_train_paired[sub_train_paired["subject"].isin(paired_subjects)])
        assert not set(sub_tgt["subject"]).intersection(sub_val["subject"])
        m_conn, _ = fit_conn_fold(
            torch, cache, sub_train_extra, sub_tgt, None, labels, ref_conn_epochs, device,
            SEED + 8000 + pool_seed + int(sub_f), mode="cdan", coral_weight=50.0, im_weight=0.08,
            horizon_epochs=ref_conn_epochs, src_per_person=src_pp_conn, tgt_per_person=tgt_pp_conn,
        )
        p_conn, _ = predict_models(torch, [m_conn], cache, sub_val, device)
        oof_conn.append(p_conn)

        p_bp = fit_predict_bandpower(bp_map, sub_train_paired, sub_val)
        oof_bp.append(p_bp)

    spec_df = pd.concat(oof_spec, ignore_index=True).sort_values(KEY).reset_index(drop=True)
    conn_df = pd.concat(oof_conn, ignore_index=True).sort_values(KEY).reset_index(drop=True)
    bp_df = pd.concat(oof_bp, ignore_index=True).sort_values(KEY).reset_index(drop=True)
    connbp_df, meta_coef = stack_two_oof_scipy(conn_df, bp_df, C=0.2)

    return {
        "spectral_tbl": spec_df.set_index("subject")[CLASS_LIST],
        "conn_bp_tbl": connbp_df.set_index("subject")[CLASS_LIST],
        "spec_oof_ba": float(recalls(spec_df).mean()),
        "conn_oof_ba": float(recalls(conn_df).mean()),
        "bp_oof_ba": float(recalls(bp_df).mean()),
        "conn_bp_oof_ba": float(recalls(connbp_df).mean()),
        "meta_coef": meta_coef,
    }


def fit_photic_emg_distill_fold(
    torch, cache, source, target, validation, labels, ref_tbl, ch_prior,
    epochs, device, seed, *, lr=5e-4, schedule_horizon=MAX_EPOCHS, emg_cons_weight=0.5,
):
    """Fixed 63.49% EMG-robust photic distillation pipeline accepting external fold-isolated resting probabilities."""
    if validation is not None and target is not None and set(target["subject"]).intersection(validation["subject"]):
        raise ValueError("Validation subject present in target adaptation data")
    assert (labels[source.index] >= 0).all()
    assert (labels[target.index] == -1).all()
    if set(target["subject"]) != set(source["subject"]):
        raise ValueError("Paired distillation requires matching training participants in source and target")

    soft = np.zeros((len(labels), len(CLASSES)), dtype=np.float32)
    soft[target.index] = ref_tbl.loc[target["subject"], CLASS_LIST].to_numpy(dtype=np.float32)

    torch.manual_seed(seed)
    source_rng = np.random.default_rng(seed)
    target_rng = np.random.default_rng(seed + 10000)
    model = make_dual_model(torch, mode="paired_distill", two_head=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    # Fixed schedule horizon across inner CV and outer refits so epoch curves stay aligned
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(schedule_horizon, 1), eta_min=lr * 0.1)
    weights = class_weights(torch, source, device, True)

    source_groups = [g.index.to_numpy() for _, g in source.groupby("subject")]
    target_groups = [g.index.to_numpy() for _, g in target.groupby("subject")]
    history = []
    F = torch.nn.functional

    for epoch in range(epochs):
        model.train()
        src = sample_per_person(source_groups, source_rng, PER_PERSON)
        tgt = sample_target_matched(target_groups, len(src), target_rng, PER_PERSON)
        for start in range(0, len(src), BATCH):
            a = src[start:start + BATCH]
            b = tgt[start:start + BATCH]
            x_raw = torch.from_numpy(cache[a]).to(device)
            truth = torch.from_numpy(labels[a]).to(device)

            xs_clean = augment_eeg(torch, x_raw)
            xs_emg = augment_lateral_emg(torch, augment_eeg(torch, x_raw), ch_prior, mode="add", p=0.65)
            z_clean = model.encode(xs_clean)
            z_emg = model.encode(xs_emg)
            lc = model.diagnosis(z_clean)
            le = model.diagnosis(z_emg)

            s_loss = 0.5 * (
                F.cross_entropy(lc, truth, weight=weights, label_smoothing=0.05)
                + F.cross_entropy(le, truth, weight=weights, label_smoothing=0.05)
            )
            lpc, lpe = lc.log_softmax(dim=1), le.log_softmax(dim=1)
            kl_sym = 0.5 * (
                F.kl_div(lpe, lpc.exp().detach(), reduction="batchmean")
                + F.kl_div(lpc, lpe.exp().detach(), reduction="batchmean")
            )
            feat_cons = (1.0 - (F.normalize(z_clean, dim=-1) * F.normalize(z_emg, dim=-1)).sum(dim=-1)).mean()
            cons_loss = kl_sym + 0.25 * feat_cons

            xt = augment_lateral_emg(torch, augment_eeg(torch, torch.from_numpy(cache[b]).to(device)), ch_prior, mode="jitter", p=0.60)
            distill = F.kl_div(model(xt).log_softmax(dim=1), torch.from_numpy(soft[b]).to(device), reduction="batchmean")

            total = s_loss + distill + emg_cons_weight * cons_loss
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        scheduler.step()
        if validation is not None:
            val_pred, _ = predict_models(torch, [model], cache, validation, device)
            history.append(dict(epoch=epoch + 1, balanced_accuracy=float(recalls(val_pred).mean())))
    return model, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--train", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--ref-spec-epochs", type=int, default=8)
    parser.add_argument("--ref-conn-epochs", type=int, default=25)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the active Python environment")

    base_data = inputs()
    matched = matched_rest(base_data)
    paired_people = base_data.loc[base_data["dataset"].eq(PHOTO), KEY].drop_duplicates()
    paired_subjects = set(paired_people["subject"].tolist())
    packed = manifests().query("layout=='packed'").drop(columns="layout")
    extra = extra_resting_rows(base_data)

    rest_paired = base_data[base_data["dataset"].eq(REST)].copy()
    all_data = pd.concat([rest_paired, extra, packed], ignore_index=True)
    n_rest_paired = len(rest_paired)
    n_rest_all = n_rest_paired + len(extra)
    paired_rest_rows = all_data.iloc[:n_rest_paired]
    all_rest_rows = all_data.iloc[:n_rest_all]
    photo = all_data.iloc[n_rest_all:]

    match_cols = ["subject", "dataset", "start_sample", "end_sample"]
    matched_aligned = (
        all_rest_rows.reset_index().merge(matched[match_cols], on=match_cols, validate="one_to_one").set_index("index").sort_index()
    )
    matched_aligned.index.name = None

    print(
        f"Validated 73 paired participants (+ {extra['subject'].nunique()} resting-only = {all_rest_rows['subject'].nunique()} total resting), "
        f"{len(photo)} packed photic windows and {len(matched_aligned)} matched resting windows.",
        flush=True,
    )

    start = time.perf_counter()
    max_epochs = 1 if args.smoke else args.max_epochs
    ref_spec_ep = 1 if args.smoke else args.ref_spec_epochs
    ref_conn_ep = 1 if args.smoke else args.ref_conn_epochs
    src_pp_conn = 8 if args.smoke else 48
    tgt_pp_conn = 8 if args.smoke else 32
    folds = [1] if args.smoke else list(range(1, 6))
    n_seeds = 1 if args.smoke else args.seeds
    mode_tag = "smoke" if args.smoke else "full"
    out = OUTPUTS / "reference_comparison_distillation" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + mode_tag)
    out.mkdir(parents=True)
    print(out, flush=True)

    raw_hashes = verify_raw(all_data)
    labels = pd.Categorical(all_data["diagnosis"], categories=CLASSES).codes.astype("int64")
    labels[all_data["dataset"].eq(PHOTO).to_numpy()] = -1

    ref_pool_cache = {}
    outer_ref_preds = []
    photic_preds = []
    history_rows = []
    fold_info = []

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache, channels = build_cache(all_data, Path(tmp) / "windows.bin")
        ch_prior = build_lateral_profile(torch, channels, device)
        bp_map = compute_rest_bandpower(cache, all_rest_rows.index.to_numpy())
        try:
            for outer in folds:
                fstart = time.perf_counter()
                inners = sorted(base_data[base_data["test_fold"].ne(outer)]["test_fold"].unique())
                run_inners = inners[:1] if args.smoke else inners

                # Precompute / reuse fold-isolated reference probabilities by unordered active training fold set
                outer_pool_key = tuple(inners)
                if outer_pool_key not in ref_pool_cache:
                    ref_pool_cache[outer_pool_key] = build_isolated_reference_pool(
                        torch, outer_pool_key, paired_rest_rows, all_rest_rows, photo, bp_map,
                        cache, labels, ch_prior, device, paired_subjects=paired_subjects,
                        ref_spec_epochs=ref_spec_ep, ref_conn_epochs=ref_conn_ep,
                        src_pp_conn=src_pp_conn, tgt_pp_conn=tgt_pp_conn,
                    )
                for inner in run_inners:
                    inner_key = tuple(sorted(f for f in inners if f != inner))
                    if inner_key not in ref_pool_cache:
                        ref_pool_cache[inner_key] = build_isolated_reference_pool(
                            torch, inner_key, paired_rest_rows, all_rest_rows, photo, bp_map,
                            cache, labels, ch_prior, device, paired_subjects=paired_subjects,
                            ref_spec_epochs=ref_spec_ep, ref_conn_epochs=ref_conn_ep,
                            src_pp_conn=src_pp_conn, tgt_pp_conn=tgt_pp_conn,
                        )

                # Evaluate outer held-out resting performance of both reference models cleanly
                dev_paired = paired_rest_rows[paired_rest_rows["test_fold"].ne(outer)]
                dev_all_rest = all_rest_rows[all_rest_rows["test_fold"].ne(outer)]
                test_ec = paired_rest_rows[paired_rest_rows["test_fold"].eq(outer)]
                dev_tgt_full = adaptation_rows(photo, dev_paired)

                m_spec_full = fit_spectral_source_model(
                    torch, cache, dev_paired, labels, ch_prior, ref_spec_ep, device, SEED + 7500 + outer
                )
                p_ref_spec_ec, _ = predict_models(torch, [m_spec_full], cache, test_ec, device)
                m_conn_full, _ = fit_conn_fold(
                    torch, cache, dev_all_rest, dev_tgt_full, None, labels, ref_conn_ep, device,
                    SEED + 8500 + outer, mode="cdan", coral_weight=50.0, im_weight=0.08,
                    horizon_epochs=ref_conn_ep, src_per_person=src_pp_conn, tgt_per_person=tgt_pp_conn,
                )
                p_ref_conn_ec, _ = predict_models(torch, [m_conn_full], cache, test_ec, device)
                p_ref_bp_ec = fit_predict_bandpower(bp_map, dev_paired, test_ec)

                X_out = np.hstack([
                    np.log(p_ref_conn_ec.sort_values(KEY)[CLASS_LIST].to_numpy(float).clip(1e-6)),
                    np.log(p_ref_bp_ec.sort_values(KEY)[CLASS_LIST].to_numpy(float).clip(1e-6)),
                ])
                connbp_out_probs = predict_logit(ref_pool_cache[outer_pool_key]["meta_coef"], X_out)
                p_ref_connbp_ec = p_ref_conn_ec.sort_values(KEY)[KEY].copy().reset_index(drop=True)
                p_ref_connbp_ec[CLASS_LIST] = connbp_out_probs
                p_ref_connbp_ec["prediction"] = CLASSES[connbp_out_probs.argmax(axis=1)]

                outer_ref_preds.append(p_ref_spec_ec.assign(arm="spectral_reference", condition="eyes_closed"))
                outer_ref_preds.append(p_ref_connbp_ec.assign(arm="conn_bp_reference", condition="eyes_closed"))

                # Train BOTH photic distillation arms identically except for the isolated reference table
                outer_meta = ref_pool_cache[outer_pool_key]
                arm_chosen = {}
                for arm_name, tbl_key in [("spectral_reference", "spectral_tbl"), ("conn_bp_reference", "conn_bp_tbl")]:
                    scores = []
                    for inner in run_inners:
                        inner_key = tuple(sorted(f for f in inners if f != inner))
                        train_k = paired_rest_rows[paired_rest_rows["test_fold"].isin(inner_key)]
                        val_k = matched_aligned[matched_aligned["test_fold"].eq(inner)]
                        tgt_k = adaptation_rows(photo, train_k)
                        _, hist = fit_photic_emg_distill_fold(
                            torch, cache, train_k, tgt_k, val_k, labels,
                            ref_pool_cache[inner_key][tbl_key], ch_prior, max_epochs, device,
                            SEED + outer * 10 + int(inner), schedule_horizon=max_epochs,
                        )
                        history_rows.extend(dict(arm=arm_name, outer=outer, inner=int(inner), **r) for r in hist)
                        scores.append([r["balanced_accuracy"] for r in hist])

                    chosen = int(smooth_scores(scores).argmax()) + 1
                    arm_chosen[arm_name] = chosen
                    seed_models = []
                    state_bundle = {}
                    for s_idx in range(n_seeds):
                        m, _ = fit_photic_emg_distill_fold(
                            torch, cache, dev_paired, dev_tgt_full, None, labels,
                            outer_meta[tbl_key], ch_prior, chosen, device,
                            SEED + outer * 100 + s_idx, schedule_horizon=max_epochs,
                        )
                        seed_models.append(m)
                        state_bundle[f"seed_{s_idx}"] = m.state_dict()
                    torch.save(state_bundle, out / f"{arm_name}_fold_{outer}.pt")

                    test_matched = matched_aligned[matched_aligned["test_fold"].eq(outer)]
                    test_ph = photo[photo["test_fold"].eq(outer)]
                    for cond, rows_eval in [("eyes_closed", test_ec), ("eyes_closed_matched", test_matched), ("photic", test_ph)]:
                        pred, win_probs = predict_models(torch, seed_models, cache, rows_eval, device)
                        photic_preds.append(pred.assign(arm=arm_name, condition=cond))
                        if cond == "photic":
                            pooled = aggregate_windows(
                                win_probs.assign(nominal_hz=rows_eval["nominal_hz"].to_numpy()), equal_rate=True
                            )
                            photic_preds.append(pooled.assign(arm=arm_name, condition="photic_equal_rate"))

                fold_info.append(dict(
                    outer=outer,
                    spectral_chosen_epochs=arm_chosen["spectral_reference"],
                    conn_bp_chosen_epochs=arm_chosen["conn_bp_reference"],
                    outer_pool_spec_oof_ba=outer_meta["spec_oof_ba"],
                    outer_pool_connbp_oof_ba=outer_meta["conn_bp_oof_ba"],
                    elapsed_seconds=time.perf_counter() - fstart,
                ))
                print(
                    f"Completed fold {outer} ({time.perf_counter() - fstart:.1f}s): "
                    f"ref_OOF spec={outer_meta['spec_oof_ba']:.4f} vs conn_bp={outer_meta['conn_bp_oof_ba']:.4f} | "
                    f"epochs=({arm_chosen['spectral_reference']}, {arm_chosen['conn_bp_reference']})",
                    flush=True,
                )
        finally:
            close_memmap(cache)

    ph_df = pd.concat(photic_preds, ignore_index=True)
    ref_ec_df = pd.concat(outer_ref_preds, ignore_index=True)
    ph_df.to_csv(out / "participant_predictions.csv", index=False)
    ref_ec_df.to_csv(out / "reference_outer_eyes_closed_predictions.csv", index=False)
    pd.DataFrame(history_rows).to_csv(out / "validation_history.csv", index=False)

    metrics = []
    for (arm, cond), grp in ph_df.groupby(["arm", "condition"]):
        r = recalls(grp)
        metrics.append(dict(
            arm=arm, condition=cond, participants=len(grp),
            balanced_accuracy=float(r.mean()), **{f"recall_{c}": float(r[c]) for c in CLASSES},
        ))
    met_df = pd.DataFrame(metrics).sort_values(["condition", "balanced_accuracy"], ascending=[True, False])
    met_df.to_csv(out / "metrics.csv", index=False)

    ref_metrics = []
    for arm, grp in ref_ec_df.groupby("arm"):
        r = recalls(grp)
        ref_metrics.append(dict(
            reference_arm=arm, condition="eyes_closed", participants=len(grp),
            balanced_accuracy=float(r.mean()), **{f"recall_{c}": float(r[c]) for c in CLASSES},
        ))
    ref_met_df = pd.DataFrame(ref_metrics)
    ref_met_df.to_csv(out / "reference_resting_metrics.csv", index=False)

    # Head-to-head paired bootstrap comparisons on photic_equal_rate & photic flat
    arm_a_eq = ph_df[(ph_df["arm"] == "spectral_reference") & (ph_df["condition"] == "photic_equal_rate")]
    arm_b_eq = ph_df[(ph_df["arm"] == "conn_bp_reference") & (ph_df["condition"] == "photic_equal_rate")]
    arm_a_fl = ph_df[(ph_df["arm"] == "spectral_reference") & (ph_df["condition"] == "photic")]
    arm_b_fl = ph_df[(ph_df["arm"] == "conn_bp_reference") & (ph_df["condition"] == "photic")]

    emg_dir = sorted((RESULTS / "spectral_paired_distill_matchedval_packed_emg_robust").glob("*_full"))[-1]
    ref_6349 = pd.read_csv(emg_dir / "participant_predictions.csv").query("condition=='photic_equal_rate'")
    if args.smoke:
        ref_6349 = ref_6349[ref_6349["test_fold"] == 1]

    comparisons = {
        "conn_bp_minus_spectral_photic_equal_rate": paired_bootstrap_delta(arm_b_eq, arm_a_eq),
        "conn_bp_minus_spectral_photic_flat": paired_bootstrap_delta(arm_b_fl, arm_a_fl),
        "conn_bp_photic_equal_rate_vs_6349_baseline": paired_bootstrap_delta(arm_b_eq, ref_6349),
        "spectral_photic_equal_rate_vs_6349_baseline": paired_bootstrap_delta(arm_a_eq, ref_6349),
    }

    # Explicit participant transition table (wrong->correct & correct->wrong)
    piv = arm_a_eq[KEY + ["prediction"]].merge(
        arm_b_eq[KEY + ["prediction"]], on=KEY, suffixes=("_spectral_ref", "_conn_bp_ref")
    )
    piv["spectral_correct"] = piv["prediction_spectral_ref"] == piv["diagnosis"]
    piv["conn_bp_correct"] = piv["prediction_conn_bp_ref"] == piv["diagnosis"]
    piv["change"] = piv["conn_bp_correct"].astype(int) - piv["spectral_correct"].astype(int)
    piv.to_csv(out / "participant_changes.csv", index=False)

    (out / "comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")

    record = dict(
        mode=mode_tag,
        design="Controlled comparison keeping 63.49% EMG-robust photic pipeline fixed while swapping fold-isolated resting probability reference",
        resting_participants_total=int(all_rest_rows["subject"].nunique()),
        paired_participants_total=73,
        extra_resting_only_participants=int(extra["subject"].nunique()),
        connectivity_note=(
            "Inside each active sub-fold, ConnectivityCDAN uses unlabeled photic windows strictly from that sub-fold's paired training subjects "
            "(never validation or outer test participants), alongside extra resting-only participants."
        ),
        schedule_note="Shared CosineAnnealingLR horizon T_max=max_epochs across inner CV and outer refits; raw argmax + equal_rate aggregation.",
        folds=fold_info,
        seed=SEED,
        refit_seeds=n_seeds,
        max_epochs=max_epochs,
        ref_spec_epochs=ref_spec_ep,
        ref_conn_epochs=ref_conn_ep,
        elapsed_seconds=time.perf_counter() - start,
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        raw_sha256=raw_hashes,
        file_sha256={
            str(p): checksum(ROOT / p)
            for p in [*FILES, Path("scripts/train_connectivity_cdan.py"), Path("scripts/train_spectral_cdan.py"),
                      Path("scripts/run_emg_robust_distillation.py"), Path("scripts/compare_resting_reference_distillation.py")]
        },
    )
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    print("\n=== Resting Reference Held-Out Outer Metrics ===")
    print(ref_met_df.to_string(index=False))
    print("\n=== Distilled Photic & Rest Model Metrics ===")
    print(met_df.to_string(index=False))
    print("\n=== Paired Bootstrap Comparisons (Conn+BP Reference vs Spectral Reference) ===")
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
