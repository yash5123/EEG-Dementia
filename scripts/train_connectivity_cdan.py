"""Harmonic-clean spectral, 1/f slope, connectivity and multi-scale temporal CDAN with Berger source augmentation."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import pandas as pd

from check_window_stability import omissions
from train_bandpower_baseline import (
    CLASSES, FILES, OUTPUTS, PHOTO, REST, ROOT, TABLES, checksum, inputs, verify_raw,
)
from train_dann import adaptation_rows
from train_source_cnn import (
    BATCH, SEED, build_cache, class_weights, matched_rest, recalls,
)
from train_spectral_cdan import (
    FS, N_CH, N_TIME, close_memmap, coral_loss, entropy_vec, predict_models,
    smooth_scores,
)

MAX_EPOCHS = 35
SRC_PER_PERSON = 64
TGT_PER_PERSON = 32
HARMONICS_HZ = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0)
CLEAN_BAND_EDGES_HZ = (
    (1.5, 4.0),
    (4.0, 8.0),
    (8.0, 10.5),
    (10.5, 13.5),
    (13.5, 22.0),
    (22.0, 30.0),
    (30.0, 45.0),
)


def extra_resting_rows(base_data):
    """Extract audited 2 s non-overlapping resting windows for resting-only ds004504 subjects."""
    from eeg_signal import prepare_signal, read_signal

    recs = pd.read_csv(TABLES / "recordings.csv").query("source == 'raw' and dataset == @REST")
    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("source == 'raw' and dataset == @REST")
    missing_sids = sorted(set(recs["subject"]) - set(base_data["subject"]))

    extra = []
    for sid in missing_sids:
        rec = recs[recs["subject"] == sid].iloc[0]
        _, raw, _ = read_signal(rec)
        ov = overlaps.loc[sid].copy()
        if ov.classification == "candidate_only":
            for pfx in ("photo", "closed"):
                ov[pfx + "_end_seconds"] = ov[pfx + "_start_seconds"]
        sus = flags[flags["subject"] == sid]
        _, _, _, sig = prepare_signal(raw, ov, sus, False)
        n_win = sig.shape[1] // N_TIME
        wins = sig[:, : n_win * N_TIME].reshape(N_CH, n_win, N_TIME)
        finite = np.isfinite(wins).all(axis=(0, 2))
        ptp = np.ptp(wins[:, finite, :], axis=2)
        keep_idx = np.flatnonzero(finite)[(ptp.max(axis=0) <= 200.0) & (ptp.min(axis=0) >= 0.5)]
        for wi in keep_idx:
            s0 = int(wi * N_TIME)
            extra.append(
                dict(
                    subject=sid,
                    diagnosis=rec["diagnosis"],
                    dataset=REST,
                    start_sample=s0,
                    end_sample=s0 + N_TIME,
                    nominal_hz=0,
                    test_fold=0,
                )
            )
    if not extra:
        return base_data.iloc[0:0].copy()
    return pd.DataFrame(extra)


def harmonic_notch_mask(torch, half_width_hz=0.6):
    """Build rfft gain mask attenuating SSVEP fundamental/harmonic bins uniformly across domains."""
    freqs = torch.fft.rfftfreq(N_TIME, d=1.0 / FS)
    mask = torch.ones_like(freqs)
    for h in HARMONICS_HZ:
        mask[(freqs - h).abs() <= half_width_hz] = 0.0
    return freqs, mask


def make_clean_spectral_extractor(torch):
    """Extract harmonic-free alpha-decoupled spectral ratios, scalp contrasts and 1/f slopes."""
    nn = torch.nn

    class CleanSpectralFeatures(nn.Module):
        def __init__(self):
            super().__init__()
            hann = torch.hann_window(N_TIME, periodic=True)
            self.register_buffer("window", hann)
            freqs, clean = harmonic_notch_mask(torch)
            clean_bool = clean > 0.5
            masks = []
            for idx, (lo, hi) in enumerate(CLEAN_BAND_EDGES_HZ):
                if idx == len(CLEAN_BAND_EDGES_HZ) - 1:
                    m = clean_bool & (freqs >= lo) & (freqs <= hi)
                else:
                    m = clean_bool & (freqs >= lo) & (freqs < hi)
                masks.append(m.to(torch.float32))
            df = FS / float(N_TIME)
            self.register_buffer("band_mat", torch.stack(masks, dim=1) * df)

            slope_mask = clean_bool & (freqs >= 2.0) & (freqs <= 40.0)
            self.register_buffer("slope_mask", slope_mask)
            x_logf = torch.log10(freqs[slope_mask])
            xm = x_logf - x_logf.mean()
            w_slope = xm / (xm.pow(2).sum().clamp_min(1e-8))
            self.register_buffer("w_slope", w_slope)
            self.norm_scale = float(FS * (hann.pow(2).sum()))

        def forward(self, x):
            spec = torch.fft.rfft(x * self.window, dim=-1)
            psd = (spec.real.pow(2) + spec.imag.pow(2)) / self.norm_scale
            bp = torch.matmul(psd, self.band_mat).clamp_min(1e-8)  # (B, 19, 7)
            # Decouple denominator from Delta drift [0] and eyes-open Berger Alpha [2,3]:
            denom = bp[:, :, [1, 4, 5, 6]].sum(dim=-1, keepdim=True).clamp_min(1e-8)
            log_abs = torch.log(bp)
            log_ratio = log_abs - torch.log(denom)
            topo_ratio = log_abs - log_abs.mean(dim=1, keepdim=True)
            psd_s = psd[:, :, self.slope_mask].clamp_min(1e-10)
            y_logp = torch.log10(psd_s)
            slopes = torch.matmul(y_logp - y_logp.mean(dim=-1, keepdim=True), self.w_slope).unsqueeze(-1)
            return torch.cat([log_ratio, topo_ratio, slopes], dim=-1)  # (B, 19, 15)

    return CleanSpectralFeatures()


def make_connectivity_cdan_model(torch, mode="cdan", bottleneck_dim=64):
    """Build harmonic-notched temporal + clean spectral + 19x19 connectivity encoder with CDAN head."""
    nn = torch.nn
    F = nn.functional

    class HarmonicNotch(nn.Module):
        def __init__(self):
            super().__init__()
            _, mask = harmonic_notch_mask(torch)
            self.register_buffer("mask", mask)

        def forward(self, x):
            xf = torch.fft.rfft(x, dim=-1) * self.mask
            return torch.fft.irfft(xf, n=N_TIME, dim=-1)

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

    class CleanSpectralBranch(nn.Module):
        def __init__(self, out_dim=48):
            super().__init__()
            self.extractor = make_clean_spectral_extractor(torch)
            in_bins = len(CLEAN_BAND_EDGES_HZ) * 2 + 1
            self.per_ch = nn.Conv1d(in_bins, 16, kernel_size=1)
            self.mix = nn.Sequential(
                nn.Flatten(),
                nn.Linear(N_CH * 16, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Dropout(0.25),
            )

        def forward(self, x):
            feat = self.extractor(x).transpose(1, 2)  # (B, 15, 19)
            return self.mix(F.gelu(self.per_ch(feat)))

    class ConnectivityBranch(nn.Module):
        def __init__(self, out_dim=32):
            super().__init__()
            iu0, iu1 = torch.triu_indices(N_CH, N_CH, offset=1)
            self.register_buffer("iu0", iu0)
            self.register_buffer("iu1", iu1)
            n_pairs = len(iu0)  # 171
            self.net = nn.Sequential(
                nn.Dropout(0.30),
                nn.Linear(n_pairs, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
            )

        def forward(self, x):
            xc = x - x.mean(dim=-1, keepdim=True)
            std = xc.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
            xn = xc / std
            corr = torch.bmm(xn, xn.transpose(1, 2)) / float(N_TIME)
            tri = corr[:, self.iu0, self.iu1].clamp(-0.98, 0.98)
            return self.net(torch.atanh(tri))

    class ConnectivityCDANModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.notch = HarmonicNotch()
            self.temporal = MultiScaleTemporalBranch(48)
            self.spectral = CleanSpectralBranch(48)
            self.connectivity = ConnectivityBranch(32)
            self.fuse = nn.Sequential(
                nn.Linear(48 + 48 + 32, bottleneck_dim),
                nn.LayerNorm(bottleneck_dim),
                nn.GELU(),
            )
            self.diagnosis = nn.Sequential(
                nn.Dropout(0.30),
                nn.Linear(bottleneck_dim, len(CLASSES)),
            )
            dom_in = bottleneck_dim * len(CLASSES) if mode == "cdan" else bottleneck_dim
            self.domain = nn.Sequential(
                nn.Linear(dom_in, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.20),
                nn.Linear(64, 2),
            )

        def encode(self, x):
            # Spectral branch internally computes clean harmonic-masked PSD on raw CAR;
            # Temporal + Connectivity operate on uniformly harmonic-notched signal.
            xc = self.notch(x)
            zt = self.temporal(xc)
            zs = self.spectral(x)
            zc = self.connectivity(xc)
            return self.fuse(torch.cat([zt, zs, zc], dim=-1))

        def forward(self, x):
            return self.diagnosis(self.encode(x))

    return ConnectivityCDANModel()


def sample_per_person(groups, rng, per_person):
    indices = np.concatenate([rng.choice(ids, per_person, replace=len(ids) < per_person) for ids in groups])
    rng.shuffle(indices)
    return indices


def sample_target_matched(target_groups, target_len, rng, per_person):
    """Draw balanced per-person target windows and cycle cleanly to match source length."""
    chunks = []
    drawn = 0
    while drawn < target_len:
        part = sample_per_person(target_groups, rng, per_person)
        chunks.append(part)
        drawn += len(part)
    return np.concatenate(chunks)[:target_len]


def augment_domain_eeg(
    torch,
    x,
    *,
    is_source=True,
    alpha_sim_prob=0.5,
    noise_std=0.05,
    cutout_len=75,
    ch_jitter=0.06,
    alpha_freqs_mask=None,
):
    """Apply label-preserving EEG regularization plus eyes-open Alpha attenuation on source batches."""
    if is_source and alpha_sim_prob > 0 and alpha_freqs_mask is not None:
        apply_alpha = torch.rand(x.size(0), device=x.device) < alpha_sim_prob
        if apply_alpha.any():
            # Simulate Berger eyes-open Alpha drop (~0.18-0.55 amplitude scaling across 7.5-13.0 Hz).
            scale_a = torch.empty(int(apply_alpha.sum()), 1, 1, device=x.device).uniform_(0.35, 0.70)
            xf = torch.fft.rfft(x[apply_alpha], dim=-1)
            gain = 1.0 - (1.0 - scale_a) * alpha_freqs_mask
            x = x.clone()
            x[apply_alpha] = torch.fft.irfft(xf * gain, n=N_TIME, dim=-1)

    if ch_jitter > 0:
        scale = torch.exp(torch.randn(x.size(0), x.size(1), 1, device=x.device) * ch_jitter)
        x = x * scale
        x = x - x.mean(dim=1, keepdim=True)
    if cutout_len > 0 and x.size(-1) > cutout_len:
        starts = torch.randint(0, x.size(-1) - cutout_len, (x.size(0),), device=x.device)
        offsets = torch.arange(cutout_len, device=x.device).unsqueeze(0)
        idx = (starts.unsqueeze(1) + offsets).unsqueeze(1).expand(-1, x.size(1), -1)
        cut_mask = torch.ones_like(x).scatter(2, idx, 0.0)
        apply_cut = (torch.rand(x.size(0), 1, 1, device=x.device) < 0.5).to(x.dtype)
        x = x * (1.0 - apply_cut * (1.0 - cut_mask))
    if noise_std > 0:
        rms = x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-5)
        x = x + noise_std * rms * torch.randn_like(x)
        x = x - x.mean(dim=1, keepdim=True)
    return x


def fit_fold(
    torch,
    cache,
    source,
    target,
    validation,
    labels,
    epochs,
    device,
    seed,
    *,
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
):
    if validation is not None and target is not None and set(target.subject).intersection(validation.subject):
        raise ValueError("Validation subject present in target adaptation data")
    assert (labels[source.index] >= 0).all()
    if target is not None:
        assert (labels[target.index] == -1).all()

    torch.manual_seed(seed)
    source_rng = np.random.default_rng(seed)
    target_rng = np.random.default_rng(seed + 10000)
    model = make_connectivity_cdan_model(torch, mode=mode).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1
    )
    weights = class_weights(torch, source, device, balanced)
    counts = source.drop_duplicates("subject").diagnosis.value_counts().reindex(CLASSES, fill_value=0)
    source_prior = torch.tensor(
        (counts.to_numpy() / max(counts.sum(), 1)), dtype=torch.float32, device=device
    )

    freqs = torch.fft.rfftfreq(N_TIME, d=1.0 / FS, device=device)
    alpha_freqs_mask = ((freqs >= 7.5) & (freqs <= 13.0)).to(torch.float32)

    source_groups = [g.index.to_numpy() for _, g in source.groupby("subject")]
    target_groups = [g.index.to_numpy() for _, g in target.groupby("subject")] if target is not None else None
    history = []

    for epoch in range(epochs):
        model.train()
        src = sample_per_person(source_groups, source_rng, src_per_person)
        tgt = (
            sample_target_matched(target_groups, len(src), target_rng, tgt_per_person)
            if target_groups is not None
            else None
        )
        batches = (len(src) + BATCH - 1) // BATCH
        totals = torch.zeros(4, device=device)

        for step, start in enumerate(range(0, len(src), BATCH)):
            a = src[start : start + BATCH]
            n = len(a)
            progress = (epoch * batches + step) / max(horizon_epochs * batches - 1, 1)
            strength = float(2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0)
            ce = torch.nn.functional.cross_entropy

            xs = augment_domain_eeg(
                torch,
                torch.from_numpy(cache[a]).to(device),
                is_source=True,
                alpha_sim_prob=alpha_sim_prob,
                alpha_freqs_mask=alpha_freqs_mask,
            )

            if mode == "source_only":
                zs = model.encode(xs)
                logits_s = model.diagnosis(zs)
                s_loss = ce(
                    logits_s, torch.from_numpy(labels[a]).to(device),
                    weight=weights, label_smoothing=0.05,
                )
                d_loss = torch.zeros((), device=device)
                c_loss = torch.zeros((), device=device)
                i_loss = torch.zeros((), device=device)
                total_loss = s_loss
            else:
                b = tgt[start : start + BATCH]
                xt = augment_domain_eeg(
                    torch,
                    torch.from_numpy(cache[b]).to(device),
                    is_source=False,
                    alpha_sim_prob=0.0,
                )
                x_all = torch.cat([xs, xt], dim=0)
                z = model.encode(x_all)
                logits = model.diagnosis(z)
                probs = torch.softmax(logits, dim=-1)

                s_loss = ce(
                    logits[:n], torch.from_numpy(labels[a]).to(device),
                    weight=weights, label_smoothing=0.05,
                )

                z_rev = z.detach() - strength * (z - z.detach())
                if mode == "cdan":
                    p_det = probs.detach()
                    dom_in = (z_rev.unsqueeze(2) * p_det.unsqueeze(1)).reshape(2 * n, -1)
                    dom_logits = model.domain(dom_in)
                    dom_ids = torch.arange(2, device=device).repeat_interleave(n)
                    ent_w = 1.0 + torch.exp(-entropy_vec(torch, p_det))
                    ws = ent_w[:n] / ent_w[:n].mean().clamp_min(1e-6)
                    wt = ent_w[n:] / ent_w[n:].mean().clamp_min(1e-6)
                    w_dom = torch.cat([ws, wt], dim=0)
                    d_loss = (ce(dom_logits, dom_ids, reduction="none") * w_dom).mean()
                else:
                    dom_logits = model.domain(z_rev)
                    dom_ids = torch.arange(2, device=device).repeat_interleave(n)
                    d_loss = ce(dom_logits, dom_ids)

                c_loss = coral_loss(torch, z[:n], z[n:]) if coral_weight > 0 else torch.zeros((), device=device)
                if im_weight > 0:
                    pt = probs[n:]
                    ent_ind = entropy_vec(torch, pt).mean()
                    p_mean = pt.mean(dim=0)
                    div_kl = (
                        p_mean * (torch.log(p_mean.clamp_min(1e-8)) - torch.log(source_prior.clamp_min(1e-8)))
                    ).sum()
                    i_loss = 0.5 * ent_ind + 1.0 * div_kl
                else:
                    i_loss = torch.zeros((), device=device)

                total_loss = (
                    s_loss
                    + domain_weight * d_loss
                    + (strength * coral_weight) * c_loss
                    + (strength * im_weight) * i_loss
                )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            totals += torch.stack([s_loss.detach(), d_loss.detach(), c_loss.detach(), i_loss.detach()]) * n

        scheduler.step()
        if validation is not None:
            val_pred, _ = predict_models(torch, [model], cache, validation, device)
            score = recalls(val_pred).mean()
            sl, dl, cl, il = (totals / len(src)).tolist()
            history.append(
                dict(
                    epoch=epoch + 1,
                    balanced_accuracy=score,
                    source_loss=sl,
                    domain_loss=dl,
                    coral_loss=cl,
                    im_loss=il,
                    lambda_last=strength,
                )
            )
    return model, history


def run_experiment(args):
    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the active Python environment")

    base_data = inputs()
    matched = matched_rest(base_data)
    photo = base_data.loc[base_data.dataset.eq(PHOTO)].copy()
    pd.testing.assert_series_equal(matched.groupby("subject").size(), photo.groupby("subject").size())

    if args.extra_rest:
        extra = extra_resting_rows(base_data)
        assert set(extra.subject).isdisjoint(base_data.subject)
        assert (extra.test_fold == 0).all()
        all_data = pd.concat([base_data, extra], ignore_index=True)
    else:
        extra = base_data.iloc[0:0].copy()
        all_data = base_data

    # Assert strict disjointness across all 20 inner splits (outer test & inner val stay strictly 73-cohort).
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
        f"Validated {all_data.subject.nunique()} total participants ({base_data.subject.nunique()} paired + "
        f"{extra.subject.nunique() if len(extra) else 0} extra rest), 20 inner splits, "
        f"{len(all_data)} total windows and {len(matched)} matched resting windows.",
        flush=True,
    )
    if not (args.smoke or args.train):
        return

    start = time.perf_counter()
    epochs = 1 if args.smoke else args.max_epochs
    folds = [1] if args.smoke else list(range(1, 6))
    n_seeds = 1 if args.smoke else args.seeds
    mode_tag = "smoke" if args.smoke else "full"
    exp_name = f"connectivity_{args.mode}"
    if args.extra_rest:
        exp_name += "_extra87"
    out = OUTPUTS / exp_name / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + mode_tag)
    out.mkdir(parents=True)
    print(out, flush=True)

    raw_hashes = verify_raw(all_data)
    labels = pd.Categorical(all_data.diagnosis, categories=CLASSES).codes.astype("int64")
    labels[all_data.dataset.eq(PHOTO).to_numpy()] = -1

    predictions, histories, fold_info = [], [], []
    omission_rows, stability_rows = [], []

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache, channels = build_cache(all_data, Path(tmp) / "windows.bin")
        try:
            for outer in folds:
                fold_start = time.perf_counter()
                dev = all_data[all_data.test_fold.ne(outer) & all_data.dataset.eq(REST)]
                test = all_data[all_data.test_fold.eq(outer)]
                assert set(dev.subject).isdisjoint(test.subject)

                scores = []
                inner_folds = sorted(base_data[base_data.test_fold.ne(outer)].test_fold.unique())
                for inner in inner_folds[:1] if args.smoke else inner_folds:
                    val = dev[dev.test_fold.eq(inner)]
                    train = dev[dev.test_fold.ne(inner)]
                    tgt = None if args.mode == "source_only" else adaptation_rows(photo, train[train.subject.isin(base_data.subject)])
                    assert set(train.subject).isdisjoint(val.subject)
                    _, hist = fit_fold(
                        torch, cache, train, tgt, val, labels, epochs, device,
                        SEED + outer * 10 + int(inner),
                        mode=args.mode,
                        balanced=args.balance_classes,
                        domain_weight=args.domain_weight,
                        coral_weight=args.coral_weight,
                        im_weight=args.im_weight,
                        lr=args.lr,
                        horizon_epochs=args.max_epochs,
                        src_per_person=args.src_per_person,
                        tgt_per_person=args.tgt_per_person,
                        alpha_sim_prob=args.alpha_sim_prob,
                    )
                    histories.extend(dict(outer=outer, inner=int(inner), **r) for r in hist)
                    scores.append([r["balanced_accuracy"] for r in hist])

                chosen = int(smooth_scores(scores).argmax()) + 1
                dev_tgt = None if args.mode == "source_only" else adaptation_rows(photo, dev[dev.subject.isin(base_data.subject)])
                seed_models, state_bundle = [], {}
                for s_idx in range(n_seeds):
                    m, _ = fit_fold(
                        torch, cache, dev, dev_tgt, None, labels, chosen, device,
                        SEED + outer * 100 + s_idx,
                        mode=args.mode,
                        balanced=args.balance_classes,
                        domain_weight=args.domain_weight,
                        coral_weight=args.coral_weight,
                        im_weight=args.im_weight,
                        lr=args.lr,
                        horizon_epochs=args.max_epochs,
                        src_per_person=args.src_per_person,
                        tgt_per_person=args.tgt_per_person,
                        alpha_sim_prob=args.alpha_sim_prob,
                    )
                    seed_models.append(m)
                    state_bundle[f"seed_{s_idx}"] = m.state_dict()
                torch.save(state_bundle, out / f"fold_{outer}.pt")

                conditions = {
                    "eyes_closed": test[test.dataset.eq(REST)],
                    "photic": test[test.dataset.eq(PHOTO)],
                    "eyes_closed_matched": matched[matched.test_fold.eq(outer)],
                }
                for condition, rows in conditions.items():
                    pred, win_probs = predict_models(torch, seed_models, cache, rows, device)
                    predictions.append(pred.assign(condition=condition))
                    if condition == "photic":
                        for sid, g in rows.groupby("subject"):
                            prob = win_probs.loc[win_probs.subject == sid, CLASSES.tolist()].to_numpy(dtype=float)
                            original = CLASSES[prob.mean(axis=0).argmax()]
                            altered = omissions(prob)
                            flips = 0
                            for row, new in zip(g.itertuples(), altered):
                                flips += int(new != original)
                                omission_rows.append(
                                    dict(
                                        subject=sid, fold=outer, diagnosis=row.diagnosis,
                                        start_sample=row.start_sample, end_sample=row.end_sample,
                                        nominal_hz=row.nominal_hz, prediction=original,
                                        after_omission=new, changed=new != original,
                                    )
                                )
                            stability_rows.append(
                                dict(
                                    subject=sid, diagnosis=g.diagnosis.iloc[0], windows=len(g),
                                    eligible=len(g) > 1, omissions=len(altered),
                                    flips=flips if len(g) > 1 else None,
                                )
                            )
                fold_info.append(dict(outer=outer, epochs=chosen, seeds=n_seeds, elapsed_seconds=time.perf_counter() - fold_start))
                print(f"Completed fold {outer}, refit {n_seeds} seed(s) for {chosen} epoch(s)", flush=True)
        finally:
            close_memmap(cache)

    pred_df = pd.concat(predictions, ignore_index=True)
    metrics = []
    for condition, frame in pred_df.groupby("condition"):
        r = recalls(frame)
        metrics.append(
            dict(
                condition=condition,
                participants=len(frame),
                balanced_accuracy=r.mean(),
                **{"recall_" + c: r[c] for c in CLASSES},
            )
        )

    matched[matched.test_fold.isin(folds)].to_csv(out / "matched_windows.csv", index=False)
    pred_df.to_csv(out / "participant_predictions.csv", index=False)
    pd.DataFrame(histories).to_csv(out / "validation_history.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(omission_rows).to_csv(out / "window_omissions.csv", index=False)
    stab_df = pd.DataFrame(stability_rows)
    stab_df.to_csv(out / "participant_stability.csv", index=False)

    param_count = sum(p.numel() for p in seed_models[0].parameters())
    record = dict(
        mode=mode_tag,
        alignment_mode=args.mode,
        extra_rest_cohort=args.extra_rest,
        source_participants=int(all_data[all_data.dataset.eq(REST)].subject.nunique()),
        extra_rest_subjects=sorted(extra.subject.unique().tolist()) if len(extra) else [],
        folds=fold_info,
        seed=SEED,
        refit_seeds=n_seeds,
        batch=BATCH,
        src_windows_per_person_per_epoch=args.src_per_person,
        tgt_windows_per_person_per_epoch=args.tgt_per_person,
        max_epochs=epochs,
        optimizer="AdamW",
        learning_rate=args.lr,
        weight_decay=0.02,
        lr_schedule="CosineAnnealingLR(eta_min=0.1*lr)",
        class_balanced_loss=args.balance_classes,
        label_smoothing=0.05,
        domain_weight=args.domain_weight if args.mode != "source_only" else 0.0,
        coral_weight=args.coral_weight if args.mode != "source_only" else 0.0,
        im_weight=args.im_weight if args.mode != "source_only" else 0.0,
        alpha_sim_prob=args.alpha_sim_prob,
        harmonics_masked_hz=HARMONICS_HZ,
        clean_bands_hz=CLEAN_BAND_EDGES_HZ,
        norm="HarmonicNotch + per-window RMS + GroupNorm(temporal) + alpha-decoupled PSD + Fisher-z corr",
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
            for p in [*FILES, Path("scripts/train_source_cnn.py"), Path("scripts/train_dann.py"), Path("scripts/check_window_stability.py"), Path("scripts/train_spectral_cdan.py"), Path("scripts/train_connectivity_cdan.py")]
        },
    )
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(pd.DataFrame(metrics).to_string(index=False))
    if len(stab_df):
        print(
            f"Photic stability: {int(stab_df.flips.gt(0).sum())} of {int(stab_df.eligible.sum())} "
            f"assessable participants changed prediction at least once (total flips={int(stab_df.flips.fillna(0).sum())})."
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--train", action="store_true")
    parser.add_argument("--mode", choices=["source_only", "dann", "cdan"], default="cdan")
    parser.add_argument("--extra-rest", action="store_true", help="Include the 14 audited resting-only ds004504 subjects in source training.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--src-per-person", type=int, default=SRC_PER_PERSON)
    parser.add_argument("--tgt-per-person", type=int, default=TGT_PER_PERSON)
    parser.add_argument("--domain-weight", type=float, default=0.5)
    parser.add_argument("--coral-weight", type=float, default=50.0)
    parser.add_argument("--im-weight", type=float, default=0.08)
    parser.add_argument("--alpha-sim-prob", type=float, default=0.5)
    parser.add_argument("--no-balance-classes", dest="balance_classes", action="store_false")
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
