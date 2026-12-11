"""Exploratory 5-fold test: per-window flash-frequency (nominal_hz) conditioning on the 63.49% EMG-robust photic pipeline."""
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
from evaluate_equal_rate_photic import KEY, aggregate_windows, paired_bootstrap_delta
from evaluate_frozen_photic import manifests
from run_emg_robust_distillation import augment_lateral_emg, build_lateral_profile
from train_bandpower_baseline import CLASSES, FILES, OUTPUTS, PHOTO, REST, ROOT, checksum, verify_raw
from train_dann import adaptation_rows
from train_source_cnn import BATCH, PER_PERSON, SEED, build_cache, class_weights, inputs, matched_rest, recalls
from train_spectral_cdan import (
    BAND_EDGES_HZ, FS, MAX_EPOCHS, N_CH, N_TIME, augment_eeg, close_memmap,
    predict_models, sample_per_person, sample_target_matched, smooth_scores,
)

CLASS_LIST = CLASSES.tolist()
RESULTS = ROOT / "results"
RATE_VOCAB = (0, 3, 5, 7, 10, 15, 20, 25, 30)
RATE_TO_IDX = {hz: i for i, hz in enumerate(RATE_VOCAB)}
SYNTH_PROBE_HZ = (5, 10, 15, 20)


def hz_to_idx_array(hz_series) -> np.ndarray:
    return np.array([RATE_TO_IDX.get(int(h), 0) for h in hz_series], dtype=np.int64)


def make_rate_conditioned_model(torch, bottleneck_dim=64, *, use_dynamic_notch=False):
    """Build DualCDANModel backbone augmented with per-window nominal_hz FiLM and optional dynamic notch."""
    nn = torch.nn
    F = nn.functional

    class DynamicSpectralFeatures(nn.Module):
        def __init__(self):
            super().__init__()
            hann = torch.hann_window(N_TIME, periodic=True)
            self.register_buffer("window", hann)
            freqs = torch.fft.rfftfreq(N_TIME, d=1.0 / FS)
            self.register_buffer("freqs", freqs)
            masks = []
            for idx, (lo, hi) in enumerate(BAND_EDGES_HZ):
                if idx == len(BAND_EDGES_HZ) - 1:
                    m = (freqs >= lo) & (freqs <= hi)
                else:
                    m = (freqs >= lo) & (freqs < hi)
                masks.append(m.to(torch.float32))
            self.df = FS / float(N_TIME)
            band_bool = torch.stack(masks, dim=1)  # (F, 9)
            self.register_buffer("band_bool", band_bool)
            self.register_buffer("band_counts", band_bool.sum(dim=0).clamp_min(1.0))
            self.norm_scale = float(FS * (hann.pow(2).sum()))

        def build_notch_bins(self, hz_vals):
            """Mask active strobe fundamental f and 2nd harmonic 2f (+/-0.6 Hz) per window."""
            f_row = hz_vals.to(torch.float32).view(-1, 1)  # (B, 1)
            active = f_row > 0.5
            freqs_row = self.freqs.view(1, -1)  # (1, F)
            is_harm = ((freqs_row - f_row).abs() <= 0.6) | ((freqs_row - 2.0 * f_row).abs() <= 0.6)
            keep = torch.where(active, (~is_harm).to(torch.float32), torch.ones_like(is_harm, dtype=torch.float32))
            return keep

        def forward(self, x, hz_vals):
            spec = torch.fft.rfft(x * self.window, dim=-1)
            psd = (spec.real.pow(2) + spec.imag.pow(2)) / self.norm_scale  # (B, 19, F)
            if use_dynamic_notch:
                keep_f = self.build_notch_bins(hz_vals)  # (B, F)
                psd_masked = psd * keep_f.unsqueeze(1)
                # (B, F) @ (F, 9) -> kept bins per band per sample, rescaled to full band density
                kept_counts = torch.matmul(keep_f, self.band_bool).clamp_min(1.0)
                scale = (self.band_counts.view(1, -1) / kept_counts).unsqueeze(1)  # (B, 1, 9)
                bp = (torch.matmul(psd_masked, self.band_bool) * self.df * scale).clamp_min(1e-8)
            else:
                bp = (torch.matmul(psd, self.band_bool) * self.df).clamp_min(1e-8)
            log_abs = torch.log(bp)
            total_log = torch.log(bp.sum(dim=-1, keepdim=True).clamp_min(1e-8))
            log_rel = log_abs - total_log
            topo_rel = log_abs - log_abs.mean(dim=1, keepdim=True)
            return torch.cat([log_rel, topo_rel], dim=-1)

    class MultiScaleTemporalBranch(nn.Module):
        def __init__(self, out_dim=48):
            super().__init__()
            self.k15 = nn.Conv1d(N_CH, N_CH * 2, kernel_size=15, padding=7, groups=N_CH, bias=False)
            self.k45 = nn.Conv1d(N_CH, N_CH * 2, kernel_size=45, padding=22, groups=N_CH, bias=False)
            self.k125 = nn.Conv1d(N_CH, N_CH * 2, kernel_size=125, padding=62, groups=N_CH, bias=False)
            self.gn1 = nn.GroupNorm(6, N_CH * 6)
            self.spatial = nn.Conv1d(N_CH * 6, 48, kernel_size=1, bias=False)
            self.gn2 = nn.GroupNorm(6, 48)
            self.refine = nn.Conv1d(48, 48, kernel_size=9, padding=4, bias=False)
            self.gn3 = nn.GroupNorm(6, 48)
            self.proj = nn.Sequential(nn.Linear(96, out_dim), nn.LayerNorm(out_dim), nn.GELU())

        def forward(self, x):
            rms = x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-5)
            xn = x / rms
            h = torch.cat([self.k15(xn), self.k45(xn), self.k125(xn)], dim=1)
            h = F.gelu(self.gn1(h))
            h = F.avg_pool1d(h, 4)
            h = F.gelu(self.gn2(self.spatial(h)))
            h = F.avg_pool1d(h, 4)
            h = F.gelu(self.gn3(self.refine(h)))
            mean_pool = h.mean(dim=-1)
            std_pool = h.var(dim=-1, unbiased=False).add(1e-6).sqrt()
            return self.proj(torch.cat([mean_pool, std_pool], dim=-1))

    class SpectralBranch(nn.Module):
        def __init__(self, in_bins=len(BAND_EDGES_HZ) * 2, out_dim=48):
            super().__init__()
            self.extractor = DynamicSpectralFeatures()
            self.per_ch = nn.Conv1d(in_bins, 16, kernel_size=1)
            self.mix = nn.Sequential(
                nn.Flatten(), nn.Linear(N_CH * 16, out_dim), nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(0.25),
            )

        def forward(self, x, hz_vals):
            feat = self.extractor(x, hz_vals).transpose(1, 2)
            return self.mix(F.gelu(self.per_ch(feat)))

    class RateConditionedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.temporal = MultiScaleTemporalBranch(48)
            self.spectral = SpectralBranch(out_dim=48)
            self.fuse = nn.Sequential(
                nn.Linear(96, bottleneck_dim),
                nn.LayerNorm(bottleneck_dim),
                nn.GELU(),
            )
            self.rate_emb = nn.Embedding(len(RATE_VOCAB), 16)
            # 16 embedding + 5 physical frequency indicators
            self.film = nn.Sequential(
                nn.Linear(21, 32),
                nn.GELU(),
                nn.Linear(32, bottleneck_dim * 2),
            )
            nn.init.normal_(self.film[-1].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.film[-1].bias)
            self.diagnosis = nn.Sequential(
                nn.Dropout(0.30),
                nn.Linear(bottleneck_dim, len(CLASSES)),
            )

        def encode(self, x, hz_vals=None, notch_hz_vals=None):
            if hz_vals is None:
                hz_vals = torch.zeros(x.size(0), dtype=torch.float32, device=x.device)
            notch_in = hz_vals if notch_hz_vals is None else notch_hz_vals
            if use_dynamic_notch and (notch_in > 0.5).any():
                keep_f = self.spectral.extractor.build_notch_bins(notch_in).unsqueeze(1)
                xt = torch.fft.irfft(torch.fft.rfft(x, dim=-1) * keep_f, n=N_TIME, dim=-1)
                zt = self.temporal(xt)
            else:
                zt = self.temporal(x)
            zs = self.spectral(x, notch_in)
            z = self.fuse(torch.cat([zt, zs], dim=-1))

            # Per-window FiLM conditioning driven by nominal_hz (active on all 255 windows including 198 singletons)
            hz_f = hz_vals.to(torch.float32)
            idx = torch.tensor(hz_to_idx_array(hz_vals.detach().cpu().numpy()), dtype=torch.long, device=x.device)
            emb = self.rate_emb(idx)
            phys = torch.stack([
                (hz_f > 0.5).to(torch.float32),
                torch.log1p(hz_f) / 4.0,
                ((hz_f >= 4.0) & (hz_f <= 7.5)).to(torch.float32),
                ((hz_f >= 8.0) & (hz_f <= 13.0)).to(torch.float32),
                (hz_f > 13.0).to(torch.float32),
            ], dim=-1)
            gb = self.film(torch.cat([emb, phys], dim=-1))
            gamma, beta = gb.chunk(2, dim=-1)
            return z * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * torch.tanh(beta)

        def forward(self, x, hz_vals=None, notch_hz_vals=None):
            return self.diagnosis(self.encode(x, hz_vals=hz_vals, notch_hz_vals=notch_hz_vals))

    return RateConditionedModel()


def predict_rate_models(torch, models, cache, rows, device):
    """Predict participant-level probabilities passing each window's exact nominal_hz."""
    for m in models:
        m.eval()
    probs = []
    hz_all = rows["nominal_hz"].to_numpy(dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(rows), BATCH):
            ids = rows.index[start:start + BATCH].to_numpy()
            x = torch.from_numpy(cache[ids]).to(device)
            hz = torch.from_numpy(hz_all[start:start + BATCH]).to(device)
            avg_prob = sum(m(x, hz_vals=hz).softmax(dim=1) for m in models) / float(len(models))
            probs.append(avg_prob.cpu().numpy())
    frame = rows[KEY].copy()
    frame[CLASS_LIST] = np.concatenate(probs)
    agg = frame.groupby(KEY)[CLASS_LIST].mean().reset_index()
    agg["prediction"] = CLASSES[agg[CLASS_LIST].to_numpy().argmax(axis=1)]
    agg["windows"] = agg["subject"].map(rows["subject"].value_counts())
    return agg, frame


def fit_rate_emg_fold(
    torch, cache, source, target, validation, labels, all_hz, ch_prior,
    epochs, device, seed, *, lr=5e-4, ref_epochs=8, emg_cons_weight=0.5, use_dynamic_notch=False,
):
    """Train one inner or outer EMG-robust paired-distillation fold with per-window nominal_hz conditioning."""
    if validation is not None and target is not None and set(target["subject"]).intersection(validation["subject"]):
        raise ValueError("Validation subject present in target adaptation data")
    assert (labels[source.index] >= 0).all()
    if target is not None:
        assert (labels[target.index] == -1).all()

    if target is not None:
        if set(target["subject"]) != set(source["subject"]):
            raise ValueError("Paired distillation requires matching training participants in source and target")
        rest_ref, _ = fit_rate_emg_fold(
            torch, cache, source, None, None, labels, all_hz, ch_prior,
            ref_epochs, device, seed + 50000, lr=lr, emg_cons_weight=emg_cons_weight,
            use_dynamic_notch=use_dynamic_notch,
        )
        rest_probs, _ = predict_rate_models(torch, [rest_ref], cache, source, device)
        soft = np.zeros((len(labels), len(CLASSES)), dtype=np.float32)
        soft[target.index] = rest_probs.set_index("subject").loc[target["subject"], CLASS_LIST].to_numpy()
        del rest_ref

    torch.manual_seed(seed)
    source_rng = np.random.default_rng(seed)
    target_rng = np.random.default_rng(seed + 10000)
    model = make_rate_conditioned_model(torch, use_dynamic_notch=use_dynamic_notch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
    weights = class_weights(torch, source, device, True)

    source_groups = [g.index.to_numpy() for _, g in source.groupby("subject")]
    target_groups = [g.index.to_numpy() for _, g in target.groupby("subject")] if target is not None else None
    history = []
    F = torch.nn.functional
    probe_tensor = torch.tensor(SYNTH_PROBE_HZ, dtype=torch.float32, device=device)

    for epoch in range(epochs):
        model.train()
        src = sample_per_person(source_groups, source_rng, PER_PERSON)
        tgt = sample_target_matched(target_groups, len(src), target_rng, PER_PERSON) if target_groups is not None else None

        for start in range(0, len(src), BATCH):
            a = src[start:start + BATCH]
            x_raw = torch.from_numpy(cache[a]).to(device)
            truth = torch.from_numpy(labels[a]).to(device)
            hz_s = torch.from_numpy(all_hz[a]).to(device)  # identically 0 for resting

            if use_dynamic_notch:
                # Train resting path to be invariant to missing +/-0.6 Hz notch slits across strobe bands
                apply_notch = torch.rand(len(a), device=device) < 0.50
                rand_probe = probe_tensor[torch.randint(0, len(SYNTH_PROBE_HZ), (len(a),), device=device)]
                notch_s = torch.where(apply_notch, rand_probe, torch.zeros_like(hz_s))
            else:
                notch_s = hz_s

            xs_clean = augment_eeg(torch, x_raw)
            xs_emg = augment_lateral_emg(torch, augment_eeg(torch, x_raw), ch_prior, mode="add", p=0.65)
            z_clean = model.encode(xs_clean, hz_vals=hz_s, notch_hz_vals=notch_s)
            z_emg = model.encode(xs_emg, hz_vals=hz_s, notch_hz_vals=notch_s)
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

            if target is not None:
                b = tgt[start:start + BATCH]
                xt = augment_lateral_emg(torch, augment_eeg(torch, torch.from_numpy(cache[b]).to(device)), ch_prior, mode="jitter", p=0.60)
                hz_t = torch.from_numpy(all_hz[b]).to(device)
                distill = F.kl_div(model(xt, hz_vals=hz_t).log_softmax(dim=1), torch.from_numpy(soft[b]).to(device), reduction="batchmean")
                total = total + distill

            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        scheduler.step()
        if validation is not None:
            val_pred, _ = predict_rate_models(torch, [model], cache, validation, device)
            history.append(dict(epoch=epoch + 1, balanced_accuracy=float(recalls(val_pred).mean())))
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

    for outer in sorted(base_data["test_fold"].unique()):
        dev = all_data[all_data["test_fold"].ne(outer) & all_data["dataset"].eq(REST)]
        test = all_data[all_data["test_fold"].eq(outer)]
        assert set(dev["subject"]).isdisjoint(test["subject"])
        for inner in sorted(base_data[base_data["test_fold"].ne(outer)]["test_fold"].unique()):
            val = dev[dev["test_fold"].eq(inner)]
            train = dev[dev["test_fold"].ne(inner)]
            adapt = adaptation_rows(photo, train[train["subject"].isin(base_data["subject"])])
            if adapt["test_fold"].isin([inner, outer]).any() or set(train["subject"]).intersection(val["subject"]):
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
    out = OUTPUTS / "rate_conditioned_emg_distillation" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + mode_tag)
    out.mkdir(parents=True)
    print(out, flush=True)

    raw_hashes = verify_raw(all_data)
    labels = pd.Categorical(all_data["diagnosis"], categories=CLASSES).codes.astype("int64")
    labels[all_data["dataset"].eq(PHOTO).to_numpy()] = -1
    all_hz = all_data["nominal_hz"].to_numpy(dtype=np.float32)

    arms = [("rate_film", False), ("rate_film_harmonic_notch", True)]
    predictions, histories, fold_info, window_frames = [], [], [], []
    omission_rows = []

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache, channels = build_cache(all_data, Path(tmp) / "windows.bin")
        ch_prior = build_lateral_profile(torch, channels, device)
        try:
            for arm_name, use_notch in arms:
                for outer in folds:
                    fstart = time.perf_counter()
                    dev = all_data[all_data["test_fold"].ne(outer) & all_data["dataset"].eq(REST)]
                    scores = []
                    inner_folds = sorted(base_data[base_data["test_fold"].ne(outer)]["test_fold"].unique())
                    for inner in inner_folds[:1] if args.smoke else inner_folds:
                        val = matched[matched["test_fold"].eq(inner)]
                        train = dev[dev["test_fold"].ne(inner)]
                        tgt = adaptation_rows(photo, train[train["subject"].isin(base_data["subject"])])
                        _, hist = fit_rate_emg_fold(
                            torch, cache, train, tgt, val, labels, all_hz, ch_prior, epochs, device,
                            SEED + outer * 10 + int(inner), lr=args.lr, ref_epochs=1 if args.smoke else 8,
                            emg_cons_weight=args.emg_cons_weight, use_dynamic_notch=use_notch,
                        )
                        histories.extend(dict(arm=arm_name, outer=outer, inner=int(inner), **r) for r in hist)
                        scores.append([r["balanced_accuracy"] for r in hist])

                    chosen = int(smooth_scores(scores).argmax()) + 1
                    dev_tgt = adaptation_rows(photo, dev[dev["subject"].isin(base_data["subject"])])
                    seed_models = []
                    state_bundle = {}
                    for s_idx in range(n_seeds):
                        m, _ = fit_rate_emg_fold(
                            torch, cache, dev, dev_tgt, None, labels, all_hz, ch_prior, chosen, device,
                            SEED + outer * 100 + s_idx, lr=args.lr, ref_epochs=1 if args.smoke else 8,
                            emg_cons_weight=args.emg_cons_weight, use_dynamic_notch=use_notch,
                        )
                        seed_models.append(m)
                        state_bundle[f"seed_{s_idx}"] = m.state_dict()
                    torch.save(state_bundle, out / f"{arm_name}_fold_{outer}.pt")

                    test = all_data[all_data["test_fold"].eq(outer)]
                    conditions = {
                        "eyes_closed": test[test["dataset"].eq(REST)],
                        "photic": photo[photo["test_fold"].eq(outer)],
                        "eyes_closed_matched": matched[matched["test_fold"].eq(outer)],
                    }
                    for condition, rows in conditions.items():
                        pred, win_probs = predict_rate_models(torch, seed_models, cache, rows, device)
                        predictions.append(pred.assign(arm=arm_name, condition=condition))
                        if condition == "photic":
                            w_save = win_probs.copy()
                            w_save["nominal_hz"] = rows["nominal_hz"].to_numpy()
                            w_save["start_sample"] = rows["start_sample"].to_numpy()
                            w_save["end_sample"] = rows["end_sample"].to_numpy()
                            window_frames.append(w_save.assign(arm=arm_name))

                            pooled = aggregate_windows(w_save, equal_rate=True)
                            predictions.append(pooled.assign(arm=arm_name, condition="photic_equal_rate"))
                            for sid, g in rows.groupby("subject"):
                                prob = win_probs.loc[win_probs["subject"] == sid, CLASS_LIST].to_numpy(dtype=float)
                                original = CLASSES[prob.mean(axis=0).argmax()]
                                altered = omissions(prob)
                                for row, new in zip(g.itertuples(), altered):
                                    omission_rows.append(dict(
                                        arm=arm_name, subject=sid, fold=outer, diagnosis=row.diagnosis,
                                        start_sample=row.start_sample, end_sample=row.end_sample,
                                        nominal_hz=row.nominal_hz, prediction=original,
                                        after_omission=new, changed=new != original,
                                    ))

                    fold_info.append(dict(
                        arm=arm_name, outer=outer, epochs=chosen, seeds=n_seeds,
                        elapsed_seconds=time.perf_counter() - fstart,
                    ))
                    print(f"[{arm_name}] Completed fold {outer}, refit {n_seeds} seed(s) for {chosen} epoch(s)", flush=True)
        finally:
            close_memmap(cache)

    pred_df = pd.concat(predictions, ignore_index=True)
    pred_df.to_csv(out / "participant_predictions.csv", index=False)
    pd.concat(window_frames, ignore_index=True).to_csv(out / "photic_window_predictions.csv", index=False)
    pd.DataFrame(histories).to_csv(out / "validation_history.csv", index=False)
    pd.DataFrame(omission_rows).to_csv(out / "window_omissions.csv", index=False)

    metrics = []
    for (arm_name, condition), frame in pred_df.groupby(["arm", "condition"]):
        r = recalls(frame)
        metrics.append(dict(
            arm=arm_name, condition=condition, participants=len(frame),
            balanced_accuracy=float(r.mean()), **{f"recall_{c}": float(r[c]) for c in CLASSES},
        ))
    met_df = pd.DataFrame(metrics).sort_values(["condition", "balanced_accuracy"], ascending=[True, False])
    met_df.to_csv(out / "metrics.csv", index=False)

    emg_dir = sorted((RESULTS / "spectral_paired_distill_matchedval_packed_emg_robust").glob("*_full"))[-1]
    ref_6349 = pd.read_csv(emg_dir / "participant_predictions.csv").query("condition=='photic_equal_rate'")
    ref_6287 = pd.read_csv(RESULTS / "photic_equal_rate" / "participant_predictions.csv").query("aggregation=='equal_rate'")
    if args.smoke:
        ref_6349 = ref_6349[ref_6349["test_fold"] == 1]
        ref_6287 = ref_6287[ref_6287["test_fold"] == 1]

    comparisons = {}
    changes_frames = []
    for arm_name, _ in arms:
        cur_eq = pred_df[(pred_df["arm"] == arm_name) & (pred_df["condition"] == "photic_equal_rate")]
        comparisons[f"{arm_name}_vs_6349_emg_robust"] = paired_bootstrap_delta(cur_eq, ref_6349)
        comparisons[f"{arm_name}_vs_6287_equal_rate"] = paired_bootstrap_delta(cur_eq, ref_6287)

        ch = ref_6349[KEY + ["prediction", "rates", "windows"]].merge(
            cur_eq[KEY + ["prediction"]], on=KEY, suffixes=("_6349_baseline", f"_{arm_name}")
        )
        ch["arm"] = arm_name
        ch["single_rate_only"] = ch["rates"] == ch["windows"]
        ch["baseline_correct"] = ch["prediction_6349_baseline"] == ch["diagnosis"]
        ch["new_correct"] = ch[f"prediction_{arm_name}"] == ch["diagnosis"]
        ch["change"] = ch["new_correct"].astype(int) - ch["baseline_correct"].astype(int)
        changes_frames.append(ch.rename(columns={f"prediction_{arm_name}": "prediction_new"}))

    pd.concat(changes_frames, ignore_index=True).to_csv(out / "participant_changes.csv", index=False)
    (out / "comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")

    record = dict(
        mode=mode_tag,
        exploratory_note="Tests per-window nominal_hz FiLM conditioning (+/- dynamic f, 2f notch) on the fixed 63.49% EMG-robust photic setup.",
        folds=fold_info,
        seed=SEED,
        refit_seeds=n_seeds,
        max_epochs=epochs,
        learning_rate=args.lr,
        emg_consistency_weight=args.emg_cons_weight,
        elapsed_seconds=time.perf_counter() - start,
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        raw_sha256=raw_hashes,
        file_sha256={
            str(p): checksum(ROOT / p)
            for p in [*FILES, Path("scripts/train_spectral_cdan.py"),
                      Path("scripts/run_emg_robust_distillation.py"), Path("scripts/train_rate_conditioned_distillation.py")]
        },
    )
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("\n=== Rate-Conditioned Photic Metrics ===")
    print(met_df.to_string(index=False))
    print("\n=== Paired Bootstrap Comparisons (Arm - Reference) ===")
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
