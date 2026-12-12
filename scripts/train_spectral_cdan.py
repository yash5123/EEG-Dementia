"""Dual spectral-temporal network with conditional adversarial alignment (CDAN+E, CORAL, InfoMax)."""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import pandas as pd

from check_window_stability import omissions
from train_dann import adaptation_rows, epoch_indices
from train_source_cnn import (
    BATCH, CLASSES, FILES, OUTPUTS, PER_PERSON, PHOTO, REST, ROOT, SEED,
    TABLES, build_cache, checksum, class_weights, inputs, matched_rest,
    prepare_signal, read_signal, recalls, verify_raw,
)

FS = 500
N_TIME = 1000
N_CH = 19
MAX_EPOCHS = 25
BAND_EDGES_HZ = (
    (0.5, 2.0),
    (2.0, 4.0),
    (4.0, 6.0),
    (6.0, 8.0),
    (8.0, 10.5),
    (10.5, 13.0),
    (13.0, 20.0),
    (20.0, 30.0),
    (30.0, 45.0),
)


def extra_resting_rows(base_data):
    """Extract audited 2 s non-overlapping resting windows for resting-only ds004504 subjects."""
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


def make_spectral_extractor(torch, n_time=N_TIME):
    """Build GPU/CPU Hann-windowed spectral extractor returning scale-invariant log band ratios & topographies."""
    nn = torch.nn

    class SpectralFeatures(nn.Module):
        def __init__(self):
            super().__init__()
            hann = torch.hann_window(n_time, periodic=True)
            self.register_buffer("window", hann)
            freqs = torch.fft.rfftfreq(n_time, d=1.0 / FS)
            masks = []
            for idx, (lo, hi) in enumerate(BAND_EDGES_HZ):
                if idx == len(BAND_EDGES_HZ) - 1:
                    m = (freqs >= lo) & (freqs <= hi)
                else:
                    m = (freqs >= lo) & (freqs < hi)
                masks.append(m.to(torch.float32))
            # Shape: (n_freqs, n_bands); PSD * band_mat integrates power per band.
            df = FS / float(n_time)
            band_mat = torch.stack(masks, dim=1) * df
            self.register_buffer("band_mat", band_mat)
            self.norm_scale = float(FS * (hann.pow(2).sum()))

        def forward(self, x):
            xw = x * self.window
            spec = torch.fft.rfft(xw, dim=-1)
            psd = (spec.real.pow(2) + spec.imag.pow(2)) / self.norm_scale
            bp = torch.matmul(psd, self.band_mat).clamp_min(1e-8)
            log_abs = torch.log(bp)
            total_log = torch.log(bp.sum(dim=-1, keepdim=True).clamp_min(1e-8))
            log_rel = log_abs - total_log
            topo_rel = log_abs - log_abs.mean(dim=1, keepdim=True)
            # Shape: (B, 19, 18) -> completely invariant to global gain shifts across rest/photic.
            return torch.cat([log_rel, topo_rel], dim=-1)

    return SpectralFeatures()


def make_dual_model(torch, mode="cdan", bottleneck_dim=64, *, two_head=False, n_time=N_TIME):
    """Build GroupNorm multi-scale temporal + spectral fusion encoder with diagnosis and domain heads."""
    nn = torch.nn
    F = nn.functional

    class MultiScaleTemporalBranch(nn.Module):
        def __init__(self, out_dim=48):
            super().__init__()
            # Depthwise per-channel multi-scale filterbank across fast/medium/slow EEG cycles.
            self.k15 = nn.Conv1d(N_CH, N_CH * 2, kernel_size=15, padding=7, groups=N_CH, bias=False)
            self.k45 = nn.Conv1d(N_CH, N_CH * 2, kernel_size=45, padding=22, groups=N_CH, bias=False)
            self.k125 = nn.Conv1d(N_CH, N_CH * 2, kernel_size=125, padding=62, groups=N_CH, bias=False)
            self.gn1 = nn.GroupNorm(6, N_CH * 6)
            self.spatial = nn.Conv1d(N_CH * 6, 48, kernel_size=1, bias=False)
            self.gn2 = nn.GroupNorm(6, 48)
            self.refine = nn.Conv1d(48, 48, kernel_size=9, padding=4, bias=False)
            self.gn3 = nn.GroupNorm(6, 48)
            self.proj = nn.Sequential(
                nn.Linear(96, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
            )

        def forward(self, x):
            # Preserve inter-channel ratios while removing global amplitude shifts across rest/photic.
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
            self.extractor = make_spectral_extractor(torch, n_time)
            self.per_ch = nn.Conv1d(in_bins, 16, kernel_size=1)
            self.mix = nn.Sequential(
                nn.Flatten(),
                nn.Linear(N_CH * 16, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Dropout(0.25),
            )

        def forward(self, x):
            feat = self.extractor(x).transpose(1, 2)  # (B, 18, 19)
            h = F.gelu(self.per_ch(feat))
            return self.mix(h)

    class HierarchicalDiagnosis(nn.Module):
        def __init__(self):
            super().__init__()
            self.dropout = nn.Dropout(0.30)
            self.dementia = nn.Linear(bottleneck_dim, 1)
            self.ftd_given_dementia = nn.Linear(bottleneck_dim, 1)

        def binary_logits(self, features):
            z = self.dropout(features)
            return self.dementia(z).flatten(), self.ftd_given_dementia(z).flatten()

        def forward(self, features):
            dementia, ftd = self.binary_logits(features)
            patient = F.logsigmoid(dementia)
            return torch.stack((patient + F.logsigmoid(-ftd), patient + F.logsigmoid(ftd),
                                F.logsigmoid(-dementia)), dim=1)

    class DualCDANModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.temporal = MultiScaleTemporalBranch(48)
            self.spectral = SpectralBranch(out_dim=48)
            self.fuse = nn.Sequential(
                nn.Linear(96, bottleneck_dim),
                nn.LayerNorm(bottleneck_dim),
                nn.GELU(),
            )
            self.diagnosis = HierarchicalDiagnosis() if two_head else nn.Sequential(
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
            zt = self.temporal(x)
            zs = self.spectral(x)
            return self.fuse(torch.cat([zt, zs], dim=-1))

        def forward(self, x):
            return self.diagnosis(self.encode(x))

    return DualCDANModel()


def coral_loss(torch, z_source, z_target):
    """Deep CORAL covariance alignment loss between source and target bottleneck representations."""
    d = z_source.size(1)

    def cov(z):
        n = z.size(0)
        centered = z - z.mean(dim=0, keepdim=True)
        return (centered.t() @ centered) / max(n - 1, 1)

    cs = cov(z_source)
    ct = cov(z_target)
    return ((cs - ct).pow(2).sum()) / (4.0 * d * d)


def entropy_vec(torch, probs):
    return -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)


def augment_eeg(torch, x, noise_std=0.05, cutout_len=75, ch_jitter=0.08):
    """Light label-preserving waveform augmentation applied on GPU only during training."""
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


def predict_models(torch, models, cache, rows, device):
    """Predict participant-level probabilities, optionally ensembling multiple seed checkpoints."""
    for m in models:
        m.eval()
    probs = []
    with torch.inference_mode():
        for start in range(0, len(rows), BATCH):
            ids = rows.index[start:start + BATCH].to_numpy()
            x = torch.from_numpy(cache[ids]).to(device)
            avg_prob = sum(m(x).softmax(dim=1) for m in models) / float(len(models))
            probs.append(avg_prob.cpu().numpy())
    frame = rows[["subject", "diagnosis", "test_fold"]].copy()
    frame[CLASSES.tolist()] = np.concatenate(probs)
    agg = frame.groupby(["subject", "diagnosis", "test_fold"])[CLASSES.tolist()].mean().reset_index()
    agg["prediction"] = CLASSES[agg[CLASSES].to_numpy().argmax(axis=1)]
    agg["windows"] = agg["subject"].map(rows["subject"].value_counts())
    return agg, frame


def smooth_scores(scores):
    """Apply gentle 3-tap [0.25, 0.5, 0.25] smoothing across epochs to suppress single-epoch noise."""
    arr = np.asarray(scores, dtype=float)
    if arr.shape[1] < 3:
        return arr.mean(axis=0)
    mean_curve = arr.mean(axis=0)
    smoothed = mean_curve.copy()
    smoothed[1:-1] = 0.25 * mean_curve[:-2] + 0.5 * mean_curve[1:-1] + 0.25 * mean_curve[2:]
    smoothed[0] = 0.75 * mean_curve[0] + 0.25 * mean_curve[1]
    smoothed[-1] = 0.25 * mean_curve[-2] + 0.75 * mean_curve[-1]
    return smoothed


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
    use_coral=True,
    use_im=True,
    domain_weight=0.5,
    coral_weight=1.0,
    im_weight=0.2,
    lr=5e-4,
    horizon_epochs=MAX_EPOCHS,
    teacher_epochs=8,
    two_head=False,
    participant_loss=False,
    equal_rate_validation=False,
):
    """Train one inner fold or one outer seed checkpoint."""
    if validation is not None and target is not None and set(target.subject).intersection(validation.subject):
        raise ValueError("Validation subject present in target adaptation data")
    assert (labels[source.index] >= 0).all()
    if target is not None:
        assert (labels[target.index] == -1).all()

    if mode == "paired_distill":
        if target is None or set(target.subject) != set(source.subject):
            raise ValueError("Paired distillation requires a target for each training participant")
        teacher, _ = fit_fold(torch, cache, source, None, None, labels, teacher_epochs,
                              device, seed + 50000, mode="source_only", balanced=balanced, lr=lr)
        rest_probs, _ = predict_models(torch, [teacher], cache, source, device)
        soft = np.zeros((len(labels), len(CLASSES)), dtype=np.float32)
        soft[target.index] = rest_probs.set_index("subject").loc[target.subject, CLASSES.tolist()].to_numpy()
        del teacher

    torch.manual_seed(seed)
    source_rng = np.random.default_rng(seed)
    target_rng = np.random.default_rng(seed + 10000)
    model = make_dual_model(torch, mode=mode, two_head=two_head).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1
    )
    weights = class_weights(torch, source, device, balanced)
    counts = source.drop_duplicates("subject").diagnosis.value_counts().reindex(CLASSES, fill_value=0)
    source_prior = torch.tensor(
        (counts.to_numpy() / max(counts.sum(), 1)), dtype=torch.float32, device=device
    )

    source_groups = [g.index.to_numpy() for _, g in source.groupby("subject")]
    target_groups = [g.index.to_numpy() for _, g in target.groupby("subject")] if target is not None else None
    if participant_loss:
        rate_groups = target.groupby(["subject", "nominal_hz"])
        # A window contributes 1 / (number of rates * windows at its rate).
        row_weights = 1 / (rate_groups.subject.transform("size") *
                           target.groupby("subject").nominal_hz.transform("nunique"))
        bag_weights = [row_weights.loc[ids].to_numpy(dtype=np.float32) for ids in target_groups]
        np.testing.assert_allclose([w.sum() for w in bag_weights], 1, atol=1e-6)
    history = []

    for epoch in range(epochs):
        model.train()
        src = sample_per_person(source_groups, source_rng, PER_PERSON)
        tgt = (
            sample_target_matched(target_groups, len(src), target_rng, PER_PERSON)
            if target_groups is not None and not participant_loss
            else None
        )
        batches = (len(src) + BATCH - 1) // BATCH
        if participant_loss:
            # Eight complete bags per participant per epoch, with the source step schedule.
            order = target_rng.permutation(np.repeat(np.arange(len(target_groups)), 8))
            bag_batches = np.array_split(order, batches)
        totals = torch.zeros(4, device=device)
        distill_total = torch.zeros((), device=device)

        for step, start in enumerate(range(0, len(src), BATCH)):
            a = src[start:start + BATCH]
            n = len(a)
            progress = (epoch * batches + step) / max(horizon_epochs * batches - 1, 1)
            strength = float(2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0)
            ce = torch.nn.functional.cross_entropy

            if mode in ("source_only", "paired_distill"):
                xs = augment_eeg(torch, torch.from_numpy(cache[a]).to(device))
                zs = model.encode(xs)
                truth = torch.from_numpy(labels[a]).to(device)
                if two_head:
                    dementia, ftd = model.diagnosis.binary_logits(zs)
                    patient = truth != 2
                    bce = torch.nn.functional.binary_cross_entropy_with_logits
                    screen_loss = bce(dementia, 0.95 * patient.float() + 0.025, reduction="none")
                    subtype_loss = bce(ftd, 0.95 * truth.eq(1).float() + 0.025, reduction="none")
                    per_row = screen_loss + patient * subtype_loss
                    s_loss = (weights[truth] * per_row).sum() / weights[truth].sum() if weights is not None else per_row.mean()
                else:
                    s_loss = ce(model.diagnosis(zs), truth, weight=weights, label_smoothing=0.05)
                d_loss = torch.zeros((), device=device)
                c_loss = torch.zeros((), device=device)
                i_loss = torch.zeros((), device=device)
                total_loss = s_loss
                if participant_loss:
                    group_ids = bag_batches[step]
                    bags = [target_groups[i] for i in group_ids]
                    ids = np.concatenate(bags)
                    xt = augment_eeg(torch, torch.from_numpy(cache[ids]).to(device))
                    probs = model(xt).softmax(dim=1)
                    weights_t = torch.from_numpy(np.concatenate([bag_weights[i] for i in group_ids])).to(device)
                    weighted = probs * weights_t[:, None]
                    pooled = torch.stack([part.sum(0) for part in weighted.split([len(bag) for bag in bags])])
                    teachers = torch.from_numpy(soft[[bag[0] for bag in bags]]).to(device)
                    distill = torch.nn.functional.kl_div(pooled.clamp_min(1e-10).log(), teachers, reduction="batchmean")
                    total_loss = total_loss + distill
                    distill_total += distill.detach() * n
                elif mode == "paired_distill":
                    b = tgt[start:start + BATCH]
                    xt = augment_eeg(torch, torch.from_numpy(cache[b]).to(device))
                    distill = torch.nn.functional.kl_div(
                        model(xt).log_softmax(dim=1), torch.from_numpy(soft[b]).to(device),
                        reduction="batchmean",
                    )
                    total_loss = total_loss + distill
                    distill_total += distill.detach() * n
            else:
                b = tgt[start:start + BATCH]
                x_all = augment_eeg(torch, torch.from_numpy(cache[np.concatenate([a, b])]).to(device))
                z = model.encode(x_all)
                logits = model.diagnosis(z)
                probs = torch.softmax(logits, dim=-1)

                s_loss = ce(
                    logits[:n], torch.from_numpy(labels[a]).to(device),
                    weight=weights, label_smoothing=0.05,
                )

                # Identity forward pass, gradient -strength into encoder.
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

                c_loss = coral_loss(torch, z[:n], z[n:]) if use_coral else torch.zeros((), device=device)
                if use_im:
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
            val_pred, val_windows = predict_models(torch, [model], cache, validation, device)
            if equal_rate_validation:
                from evaluate_equal_rate_photic import aggregate_windows
                val_pred = aggregate_windows(val_windows.assign(nominal_hz=validation.nominal_hz), equal_rate=True)
            score = recalls(val_pred).mean()
            sl, dl, cl, il = (totals / len(src)).tolist()
            history.append(dict(
                epoch=epoch + 1,
                balanced_accuracy=score,
                source_loss=sl,
                domain_loss=dl,
                coral_loss=cl,
                im_loss=il,
                lambda_last=strength,
            ))
            if mode == "paired_distill":
                history[-1]["distillation_kl"] = (distill_total / len(src)).item()
    return model, history


def close_memmap(cache):
    """Explicitly close memmap handle before deleting temporary directory (Windows safe)."""
    mmap_obj = getattr(cache, "_mmap", None)
    del cache
    gc.collect()
    if mmap_obj is not None:
        mmap_obj.close()


def run_experiment(args, *, packed_photo=None, two_head=False, participant_loss=False):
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

    if packed_photo is not None:
        if args.extra_rest or args.mode != "paired_distill" or not args.matched_validation:
            raise ValueError("Packed comparison requires paired distillation with canonical matched validation")
        # Preserve the original resting indices used by matched_rest and the cache.
        all_data = pd.concat([base_data, packed_photo], ignore_index=True)
        photo = all_data.iloc[len(base_data):]

    # Assert strict disjointness on all 20 inner splits (outer test & inner val stay strictly 73-cohort).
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
    exp_name = f"spectral_{args.mode}"
    if args.matched_validation:
        exp_name += "_matchedval"
    if packed_photo is not None:
        exp_name += "_packed"
    if two_head:
        exp_name += "_two_head"
    if participant_loss:
        exp_name += "_participant_loss"
    if not args.balance_classes:
        exp_name += "_unbalanced"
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
                    if args.matched_validation:
                        val = matched[matched.test_fold.eq(inner)]
                    tgt = (
                        None
                        if args.mode == "source_only"
                        else adaptation_rows(photo, train[train.subject.isin(base_data.subject)])
                    )
                    assert set(train.subject).isdisjoint(val.subject)
                    _, hist = fit_fold(
                        torch, cache, train, tgt, val, labels, epochs, device,
                        SEED + outer * 10 + int(inner),
                        mode=args.mode,
                        teacher_epochs=1 if args.smoke else 8,
                        two_head=two_head,
                        participant_loss=participant_loss,
                        balanced=args.balance_classes,
                        use_coral=not args.no_coral,
                        use_im=not args.no_im,
                        domain_weight=args.domain_weight,
                        coral_weight=args.coral_weight,
                        im_weight=args.im_weight,
                        lr=args.lr,
                        horizon_epochs=args.max_epochs,
                    )
                    histories.extend(dict(outer=outer, inner=int(inner), **r) for r in hist)
                    scores.append([r["balanced_accuracy"] for r in hist])

                smoothed = smooth_scores(scores)
                chosen = int(smoothed.argmax()) + 1

                dev_tgt = (
                    None
                    if args.mode == "source_only"
                    else adaptation_rows(photo, dev[dev.subject.isin(base_data.subject)])
                )
                seed_models = []
                state_bundle = {}
                for s_idx in range(n_seeds):
                    m, _ = fit_fold(
                        torch, cache, dev, dev_tgt, None, labels, chosen, device,
                        SEED + outer * 100 + s_idx,
                        mode=args.mode,
                        teacher_epochs=1 if args.smoke else 8,
                        two_head=two_head,
                        participant_loss=participant_loss,
                        balanced=args.balance_classes,
                        use_coral=not args.no_coral,
                        use_im=not args.no_im,
                        domain_weight=args.domain_weight,
                        coral_weight=args.coral_weight,
                        im_weight=args.im_weight,
                        lr=args.lr,
                        horizon_epochs=args.max_epochs,
                    )
                    seed_models.append(m)
                    state_bundle[f"seed_{s_idx}"] = m.state_dict()
                torch.save(state_bundle, out / f"fold_{outer}.pt")

                conditions = {
                    "eyes_closed": test[test.dataset.eq(REST)],
                    "photic": photo[photo.test_fold.eq(outer)],
                    "eyes_closed_matched": matched[matched.test_fold.eq(outer)],
                }
                for condition, rows in conditions.items():
                    pred, win_probs = predict_models(torch, seed_models, cache, rows, device)
                    predictions.append(pred.assign(condition=condition))
                    if condition == "photic":
                        if participant_loss:
                            from evaluate_equal_rate_photic import aggregate_windows
                            pooled = aggregate_windows(win_probs.assign(nominal_hz=rows.nominal_hz), equal_rate=True)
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

                fold_info.append(dict(
                    outer=outer, epochs=chosen, seeds=n_seeds,
                    elapsed_seconds=time.perf_counter() - fold_start,
                ))
                print(f"Completed fold {outer}, refit {n_seeds} seed(s) for {chosen} epoch(s)", flush=True)
        finally:
            close_memmap(cache)

    pred_df = pd.concat(predictions, ignore_index=True)
    metrics = []
    for condition, frame in pred_df.groupby("condition"):
        r = recalls(frame)
        metrics.append(dict(
            condition=condition,
            participants=len(frame),
            balanced_accuracy=r.mean(),
            **{"recall_" + c: r[c] for c in CLASSES},
        ))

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
        epoch_selection_condition="eyes_closed_matched" if args.matched_validation else "eyes_closed",
        extra_rest_cohort=args.extra_rest,
        source_participants=int(all_data[all_data.dataset.eq(REST)].subject.nunique()),
        extra_rest_subjects=sorted(extra.subject.unique().tolist()) if len(extra) else [],
        folds=fold_info,
        seed=SEED,
        refit_seeds=n_seeds,
        batch=BATCH,
        windows_per_person_per_epoch=PER_PERSON,
        max_epochs=epochs,
        optimizer="AdamW",
        learning_rate=args.lr,
        weight_decay=0.02,
        lr_schedule="CosineAnnealingLR(eta_min=0.1*lr)",
        class_balanced_loss=args.balance_classes,
        label_smoothing=0.05,
        use_coral=not args.no_coral if args.mode != "source_only" else False,
        use_infomax=not args.no_im if args.mode != "source_only" else False,
        domain_weight=args.domain_weight if args.mode != "source_only" else 0.0,
        coral_weight=args.coral_weight if (args.mode != "source_only" and not args.no_coral) else 0.0,
        im_weight=args.im_weight if (args.mode != "source_only" and not args.no_im) else 0.0,
        norm="per-window RMS + GroupNorm(temporal) + LayerNorm(spectral/head)",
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
            for p in [*FILES, Path("scripts/train_source_cnn.py"), Path("scripts/train_dann.py"), Path("scripts/check_window_stability.py"), Path("scripts/train_spectral_cdan.py")]
        },
    )
    if args.mode == "paired_distill":
        record.update(teacher_epochs=1 if args.smoke else 8, teacher_seed_offset=50000,
                      teacher_target="mean training-participant resting probabilities",
                      distillation_weight=1.0, distillation_temperature=1.0,
                      use_coral=False, use_infomax=False, domain_weight=0, coral_weight=0, im_weight=0)
    if packed_photo is not None:
        record["student_head"] = "dementia and FTD conditional on dementia" if two_head else "flat"
        if participant_loss:
            record.update(distillation_unit="participant, equal rate means", target_bags_per_person_per_epoch=8,
                          primary_condition="photic_equal_rate", omission_analysis_condition="photic")
        record.update(photic_adaptation_layout="packed", photic_evaluation_layout="packed",
                      packed_windows=len(photo), matched_rest_layout="canonical")
        for path in ["results/photic_coverage/packed_candidates.csv", "scripts/run_packed_distillation.py",
                     "scripts/evaluate_frozen_photic.py", "results/photic_coverage/frozen_evaluation/participant_predictions.csv"]:
            record["file_sha256"][path] = checksum(ROOT / path)
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(pd.DataFrame(metrics).to_string(index=False))
    if len(stab_df):
        print(
            f"Photic stability: {int(stab_df.flips.gt(0).sum())} of {int(stab_df.eligible.sum())} "
            f"assessable participants changed prediction at least once (total flips={int(stab_df.flips.fillna(0).sum())})."
        )


    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--train", action="store_true")
    parser.add_argument("--mode", choices=["source_only", "dann", "cdan", "paired_distill"], default="cdan")
    parser.add_argument("--matched-validation", action="store_true")
    parser.add_argument(
        "--extra-rest",
        action="store_true",
        help="Include the 14 audited resting-only ds004504 subjects in source training.",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--domain-weight", type=float, default=0.5)
    parser.add_argument("--coral-weight", type=float, default=1.0)
    parser.add_argument("--im-weight", type=float, default=0.2)
    parser.add_argument("--no-coral", action="store_true")
    parser.add_argument("--no-im", action="store_true")
    parser.add_argument("--no-balance-classes", dest="balance_classes", action="store_false")
    args = parser.parse_args(argv)
    if args.extra_rest and args.mode == "paired_distill":
        parser.error("Paired distillation requires paired participants")
    return args


if __name__ == "__main__":
    run_experiment(parse_args())
