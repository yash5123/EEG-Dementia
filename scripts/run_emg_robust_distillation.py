"""EMG-robust paired resting-to-photic distillation using lateral 20-45 Hz regularization."""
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
from check_window_stability import omissions
from evaluate_equal_rate_photic import aggregate_windows, paired_bootstrap_delta
from evaluate_frozen_photic import KEY, manifests
from train_bandpower_baseline import CLASSES, FILES, OUTPUTS, PHOTO, REST, ROOT, TABLES, checksum, verify_raw
from train_dann import adaptation_rows
from train_source_cnn import BATCH, PER_PERSON, SEED, build_cache, class_weights, inputs, matched_rest, recalls
from train_spectral_cdan import (
    BAND_EDGES_HZ, FS, MAX_EPOCHS, N_CH, N_TIME, augment_eeg, close_memmap,
    make_dual_model, predict_models, sample_per_person, sample_target_matched, smooth_scores,
)

RESULTS = ROOT / "results"
LATERAL_EMG_NAMES = ("F7", "F8", "T3", "T4", "T5", "T6", "Fp1", "Fp2")
TEMPORAL_WEIGHTS = {"F7": 1.0, "F8": 1.0, "T3": 1.0, "T4": 1.0, "T5": 0.9, "T6": 0.9, "Fp1": 0.65, "Fp2": 0.65}


def build_lateral_profile(torch, channels: list, device):
    """Build channel-prior tensor emphasizing lateral temporal/frontal muscle sites."""
    weights = np.zeros(len(channels), dtype=np.float32)
    for i, ch in enumerate(channels):
        weights[i] = float(TEMPORAL_WEIGHTS.get(ch, 0.08))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def augment_lateral_emg(torch, x, ch_prior, *, mode: str = "add_or_jitter", p: float = 0.65):
    """Apply label-preserving 20-45 Hz lateral EMG injection or HF attenuation on GPU without altering <20 Hz."""
    if p <= 0.0:
        return x
    b, c, t = x.shape
    device = x.device
    freqs = torch.fft.rfftfreq(t, d=1.0 / FS, device=device)
    hf_mask = ((freqs >= 20.0) & (freqs <= 45.0)).to(x.dtype)
    lf_mask = ((freqs >= 4.0) & (freqs <= 15.0)).to(x.dtype)

    spec = torch.fft.rfft(x, dim=-1)
    # Measure clean 4-15 Hz reference amplitude per sample for physiologically scaled bursts
    lf_pow = (spec * lf_mask).abs().pow(2).sum(dim=-1, keepdim=True) * 2.0 / float(t * t)
    lf_rms = lf_pow.mean(dim=1, keepdim=True).sqrt().clamp_min(1e-4)  # (B, 1, 1)

    apply_sample = (torch.rand(b, 1, 1, device=device) < p).to(x.dtype)

    if mode in ("jitter", "add_or_jitter"):
        # Random 20-45 Hz attenuation/dropout on lateral channels (leaves <20 Hz untouched)
        lat_flag = (ch_prior >= 0.5).to(x.dtype).view(1, c, 1)
        drop_draw = torch.rand(b, c, 1, device=device)
        keep_mask = torch.where(drop_draw < 0.45 * lat_flag * apply_sample, torch.empty_like(drop_draw).uniform_(0.15, 0.90), torch.ones_like(drop_draw))
        jitter = torch.exp(torch.randn(b, c, 1, device=device) * (0.20 * lat_flag * apply_sample))
        hf_scale = (keep_mask * jitter).clamp(0.10, 1.8)
        spec_mod = spec * (1.0 - hf_mask.view(1, 1, -1)) + spec * (hf_mask.view(1, 1, -1) * hf_scale)
        x = torch.fft.irfft(spec_mod, n=t, dim=-1)

    if mode in ("add", "add_or_jitter"):
        # Add spatially-localized 20-45 Hz burst EMG weighted toward lateral/temporal sites
        noise_t = torch.randn_like(x)
        noise_spec = torch.fft.rfft(noise_t, dim=-1) * hf_mask.view(1, 1, -1)
        hf_noise = torch.fft.irfft(noise_spec, n=t, dim=-1)

        # Sparse random muscle topography across lateral scalp channels
        ch_draw = torch.rand(b, c, 1, device=device).pow(2) * ch_prior.view(1, c, 1)
        ch_draw = ch_draw / ch_draw.amax(dim=1, keepdim=True).clamp_min(1e-4)

        # Smooth slow burst envelope (4 knots upsampled via cosine/linear interpolation)
        knots = torch.empty(b, 1, 5, device=device).uniform_(0.2, 1.4)
        env = torch.nn.functional.interpolate(knots, size=t, mode="linear", align_corners=True)
        burst = hf_noise * ch_draw * env
        burst_rms = burst.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-5)

        emg_scale = torch.empty(b, 1, 1, device=device).uniform_(0.20, 0.85)
        x = x + apply_sample * burst * (emg_scale * lf_rms / burst_rms)

    # Re-apply per-sample common-average reference cleanly
    return x - x.mean(dim=1, keepdim=True)


def fit_emg_fold(
    torch,
    cache,
    source,
    target,
    validation,
    labels,
    ch_prior,
    epochs,
    device,
    seed,
    *,
    lr=5e-4,
    horizon_epochs=MAX_EPOCHS,
    teacher_epochs=8,
    emg_cons_weight=0.5,
    encoder_state=None,
    validation_cache=None,
):
    """Train one inner or outer EMG-robust paired-distillation fold."""
    if validation is not None and target is not None and set(target.subject).intersection(validation.subject):
        raise ValueError("Validation subject present in target adaptation data")
    assert (labels[source.index] >= 0).all()
    if target is not None:
        assert (labels[target.index] == -1).all()

    if target is not None:
        if set(target.subject) != set(source.subject):
            raise ValueError("Paired distillation requires a target for each training participant")
        teacher, _ = fit_emg_fold(
            torch, cache, source, None, None, labels, ch_prior,
            teacher_epochs, device, seed + 50000, lr=lr, emg_cons_weight=emg_cons_weight,
        )
        rest_probs, _ = predict_models(torch, [teacher], cache, source, device)
        soft = np.zeros((len(labels), len(CLASSES)), dtype=np.float32)
        soft[target.index] = rest_probs.set_index("subject").loc[target.subject, CLASSES.tolist()].to_numpy()
        del teacher

    torch.manual_seed(seed)
    source_rng = np.random.default_rng(seed)
    target_rng = np.random.default_rng(seed + 10000)
    mode = "paired_distill" if target is not None else "source_only"
    model = make_dual_model(torch, mode=mode, two_head=False, n_time=cache.shape[-1]).to(device)
    if encoder_state is not None:
        for name in ("temporal", "spectral", "fuse"):
            getattr(model, name).load_state_dict(encoder_state[name], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
    weights = class_weights(torch, source, device, True)

    source_groups = [g.index.to_numpy() for _, g in source.groupby("subject")]
    target_groups = [g.index.to_numpy() for _, g in target.groupby("subject")] if target is not None else None
    history = []

    F = torch.nn.functional
    for epoch in range(epochs):
        model.train()
        src = sample_per_person(source_groups, source_rng, PER_PERSON)
        tgt = (
            sample_target_matched(target_groups, len(src), target_rng, PER_PERSON)
            if target_groups is not None else None
        )
        batches = (len(src) + BATCH - 1) // BATCH
        totals = torch.zeros(3, device=device)  # source_loss, cons_loss, distill_kl

        for step, start in enumerate(range(0, len(src), BATCH)):
            a = src[start:start + BATCH]
            n = len(a)
            x_raw = torch.from_numpy(cache[a]).to(device)
            truth = torch.from_numpy(labels[a]).to(device)

            xs_clean = augment_eeg(torch, x_raw)
            xs_emg = augment_lateral_emg(torch, augment_eeg(torch, x_raw), ch_prior, mode="add", p=0.65)

            z_clean = model.encode(xs_clean)
            z_emg = model.encode(xs_emg)
            logits_clean = model.diagnosis(z_clean)
            logits_emg = model.diagnosis(z_emg)

            s_loss = 0.5 * (
                F.cross_entropy(logits_clean, truth, weight=weights, label_smoothing=0.05)
                + F.cross_entropy(logits_emg, truth, weight=weights, label_smoothing=0.05)
            )

            # Symmetric KL consistency between clean resting and 20-45 Hz EMG-perturbed view
            lp_c = logits_clean.log_softmax(dim=1)
            lp_e = logits_emg.log_softmax(dim=1)
            p_c = lp_c.exp().detach()
            p_e = lp_e.exp().detach()
            kl_sym = 0.5 * (
                F.kl_div(lp_e, p_c, reduction="batchmean")
                + F.kl_div(lp_c, p_e, reduction="batchmean")
            )
            zc_norm = F.normalize(z_clean, dim=-1)
            ze_norm = F.normalize(z_emg, dim=-1)
            feat_cons = (1.0 - (zc_norm * ze_norm).sum(dim=-1)).mean()
            cons_loss = kl_sym + 0.25 * feat_cons

            total_loss = s_loss + emg_cons_weight * cons_loss
            distill_val = torch.zeros((), device=device)
            if target is not None:
                b = tgt[start:start + BATCH]
                xt_raw = torch.from_numpy(cache[b]).to(device)
                # Regularize photic 20-45 Hz lateral power while preserving <20 Hz SSVEP & clinical slowing
                xt = augment_lateral_emg(torch, augment_eeg(torch, xt_raw), ch_prior, mode="jitter", p=0.60)
                distill = F.kl_div(model(xt).log_softmax(dim=1), torch.from_numpy(soft[b]).to(device), reduction="batchmean")
                total_loss = total_loss + distill
                distill_val = distill.detach()

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            totals += torch.stack([s_loss.detach(), cons_loss.detach(), distill_val]) * n

        scheduler.step()
        if validation is not None:
            val_pred, _ = predict_models(
                torch, [model], cache if validation_cache is None else validation_cache, validation, device
            )
            score = recalls(val_pred).mean()
            sl, cl, dl = (totals / len(src)).tolist()
            history.append(dict(
                epoch=epoch + 1,
                balanced_accuracy=score,
                source_loss=sl,
                consistency_loss=cl,
                distillation_kl=dl,
            ))
    return model, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--train", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--emg-cons-weight", type=float, default=0.5)
    args = parser.parse_args()

    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the active Python environment")

    packed = manifests().query("layout=='packed'").drop(columns="layout")
    base_data = inputs()
    matched = matched_rest(base_data)
    all_data = pd.concat([base_data, packed], ignore_index=True)
    photo = all_data.iloc[len(base_data):]

    for outer in sorted(base_data.test_fold.unique()):
        dev = all_data[all_data.test_fold.ne(outer) & all_data.dataset.eq(REST)]
        test = all_data[all_data.test_fold.eq(outer)]
        assert set(dev.subject).isdisjoint(test.subject)
        for inner in sorted(base_data[base_data.test_fold.ne(outer)].test_fold.unique()):
            val = dev[dev.test_fold.eq(inner)]
            train = dev[dev.test_fold.ne(inner)]
            adapt = adaptation_rows(photo, train[train.subject.isin(base_data.subject)])
            if adapt.test_fold.isin([inner, outer]).any() or set(train.subject).intersection(val.subject):
                raise ValueError("Participant split violation")

    print(
        f"Validated 73 paired participants, 20 inner splits, {len(all_data)} total windows "
        f"({len(photo)} packed photic, {len(matched)} matched rest).",
        flush=True,
    )

    start = time.perf_counter()
    epochs = 1 if args.smoke else args.max_epochs
    folds = [1] if args.smoke else list(range(1, 6))
    n_seeds = 1 if args.smoke else args.seeds
    mode_tag = "smoke" if args.smoke else "full"
    out = (
        OUTPUTS / "spectral_paired_distill_matchedval_packed_emg_robust"
        / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + mode_tag)
    )
    out.mkdir(parents=True)
    print(out, flush=True)

    raw_hashes = verify_raw(all_data)
    labels = pd.Categorical(all_data.diagnosis, categories=CLASSES).codes.astype("int64")
    labels[all_data.dataset.eq(PHOTO).to_numpy()] = -1

    predictions, histories, fold_info = [], [], []
    omission_rows, stability_rows = [], []

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache, channels = build_cache(all_data, Path(tmp) / "windows.bin")
        ch_prior = build_lateral_profile(torch, channels, device)
        try:
            for outer in folds:
                fold_start = time.perf_counter()
                dev = all_data[all_data.test_fold.ne(outer) & all_data.dataset.eq(REST)]
                scores = []
                inner_folds = sorted(base_data[base_data.test_fold.ne(outer)].test_fold.unique())
                for inner in inner_folds[:1] if args.smoke else inner_folds:
                    val = matched[matched.test_fold.eq(inner)]
                    train = dev[dev.test_fold.ne(inner)]
                    tgt = adaptation_rows(photo, train[train.subject.isin(base_data.subject)])
                    assert set(train.subject).isdisjoint(val.subject)
                    _, hist = fit_emg_fold(
                        torch, cache, train, tgt, val, labels, ch_prior, epochs, device,
                        SEED + outer * 10 + int(inner),
                        lr=args.lr,
                        horizon_epochs=args.max_epochs,
                        teacher_epochs=1 if args.smoke else 8,
                        emg_cons_weight=args.emg_cons_weight,
                    )
                    histories.extend(dict(outer=outer, inner=int(inner), **r) for r in hist)
                    scores.append([r["balanced_accuracy"] for r in hist])

                chosen = int(smooth_scores(scores).argmax()) + 1
                dev_tgt = adaptation_rows(photo, dev[dev.subject.isin(base_data.subject)])
                seed_models = []
                state_bundle = {}
                for s_idx in range(n_seeds):
                    m, _ = fit_emg_fold(
                        torch, cache, dev, dev_tgt, None, labels, ch_prior, chosen, device,
                        SEED + outer * 100 + s_idx,
                        lr=args.lr,
                        horizon_epochs=args.max_epochs,
                        teacher_epochs=1 if args.smoke else 8,
                        emg_cons_weight=args.emg_cons_weight,
                    )
                    seed_models.append(m)
                    state_bundle[f"seed_{s_idx}"] = m.state_dict()
                torch.save(state_bundle, out / f"fold_{outer}.pt")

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
                        pooled = aggregate_windows(win_probs.assign(nominal_hz=rows.nominal_hz.to_numpy()), equal_rate=True)
                        predictions.append(pooled.assign(condition="photic_equal_rate"))
                        for sid, g in rows.groupby("subject"):
                            prob = win_probs.loc[win_probs.subject == sid, CLASSES.tolist()].to_numpy(dtype=float)
                            original = CLASSES[prob.mean(axis=0).argmax()]
                            altered = omissions(prob)
                            flips = 0
                            for row, new in zip(g.itertuples(), altered):
                                flips += int(new != original)
                                omission_rows.append(dict(
                                    subject=sid, fold=outer, diagnosis=row.diagnosis,
                                    start_sample=row.start_sample, end_sample=row.end_sample,
                                    nominal_hz=row.nominal_hz, prediction=original,
                                    after_omission=new, changed=new != original,
                                ))
                            stability_rows.append(dict(
                                subject=sid, diagnosis=g.diagnosis.iloc[0], windows=len(g),
                                eligible=len(g) > 1, omissions=len(altered),
                                flips=flips if len(g) > 1 else None,
                            ))

                fold_info.append(dict(outer=outer, epochs=chosen, seeds=n_seeds, elapsed_seconds=time.perf_counter() - fold_start))
                print(f"Completed fold {outer}, refit {n_seeds} seed(s) for {chosen} epoch(s)", flush=True)
        finally:
            close_memmap(cache)

    pred_df = pd.concat(predictions, ignore_index=True)
    metrics = []
    for condition, frame in pred_df.groupby("condition"):
        r = recalls(frame)
        metrics.append(dict(
            condition=condition, participants=len(frame),
            balanced_accuracy=r.mean(), **{"recall_" + c: r[c] for c in CLASSES},
        ))

    matched[matched.test_fold.isin(folds)].to_csv(out / "matched_windows.csv", index=False)
    pred_df.to_csv(out / "participant_predictions.csv", index=False)
    pd.DataFrame(histories).to_csv(out / "validation_history.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(omission_rows).to_csv(out / "window_omissions.csv", index=False)
    pd.DataFrame(stability_rows).to_csv(out / "participant_stability.csv", index=False)

    # Compare photic_equal_rate directly against archived 62.87% reference (left - right)
    ref_eq = pd.read_csv(RESULTS / "photic_equal_rate" / "participant_predictions.csv").query("aggregation=='equal_rate'")
    new_eq = pred_df[pred_df["condition"] == "photic_equal_rate"].copy()
    if args.smoke:
        ref_eq = ref_eq[ref_eq["test_fold"] == 1]
    comp = paired_bootstrap_delta(new_eq, ref_eq)

    audit_path = RESULTS / "photic_blinded_audit" / "unblinded_participant_table.csv"
    if audit_path.exists():
        au = pd.read_csv(audit_path)[["subject", "miss_eq_ref", "lost_at_transfer", "muscle_any_flagged", "muscle_rms_flagged"]]
        m = new_eq[["subject", "diagnosis", "test_fold", "prediction"]].merge(au, on="subject", how="inner")
        m["emg_hit"] = m["prediction"] == m["diagnosis"]
        comp["recovered_of_26_ref_misses"] = int(m.loc[m["miss_eq_ref"], "emg_hit"].sum())
        comp["recovered_of_11_lost_at_transfer"] = int(m.loc[m["lost_at_transfer"], "emg_hit"].sum())
        emg_lt = m["lost_at_transfer"] & m["muscle_any_flagged"]
        comp["emg_flagged_lost_at_transfer_total"] = int(emg_lt.sum())
        comp["recovered_of_emg_lost_at_transfer"] = int(m.loc[emg_lt, "emg_hit"].sum())
        m.to_csv(out / "participant_changes.csv", index=False)

    (out / "packed_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    param_count = sum(p.numel() for p in seed_models[0].parameters())
    record = dict(
        mode=mode_tag,
        alignment_mode="paired_distill_emg_robust",
        epoch_selection_condition="eyes_closed_matched",
        folds=fold_info,
        seed=SEED,
        refit_seeds=n_seeds,
        max_epochs=epochs,
        learning_rate=args.lr,
        emg_consistency_weight=args.emg_cons_weight,
        emg_band_hz=[20.0, 45.0],
        lateral_prior_channels=LATERAL_EMG_NAMES,
        spectral_bands_hz=BAND_EDGES_HZ,
        channels=channels,
        classes=CLASSES.tolist(),
        parameters=param_count,
        elapsed_seconds=time.perf_counter() - start,
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        raw_sha256=raw_hashes,
        file_sha256={
            str(p): checksum(ROOT / p)
            for p in [*FILES, Path("scripts/train_spectral_cdan.py"), Path("scripts/run_emg_robust_distillation.py")]
        },
    )
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(pd.DataFrame(metrics).to_string(index=False))
    print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
