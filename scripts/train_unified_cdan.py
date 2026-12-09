"""Unified alpha-preserving spectral-aperiodic, imaginary-coherence, and cross-frequency consistent EEG CDAN."""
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
    CLASSES, FILES, OUTPUTS, PHOTO, REST, ROOT, checksum, inputs, verify_raw,
)
from train_connectivity_cdan import HARMONICS_HZ, harmonic_notch_mask
from train_dann import adaptation_rows
from train_source_cnn import (
    BATCH, SEED, build_cache, class_weights, matched_rest, recalls,
)
from train_spectral_cdan import (
    BAND_EDGES_HZ, FS, N_CH, N_TIME, close_memmap, coral_loss, entropy_vec,
    extra_resting_rows, predict_models, sample_per_person,
    sample_target_matched, smooth_scores,
)

MAX_EPOCHS = 35
MIN_SELECT_EPOCH = 18
SRC_PER_PERSON = 48
TGT_PER_PERSON = 32
PHOTIC_DOMAIN_MAP = {0: 0, 5: 1, 10: 2, 15: 3, 20: 4}
N_DOMAINS = 5


def dense_photic_rows(photo_df, stride_samples=250):
    """Extract additional 0.5 s overlapping photic windows strictly within contiguous paired blocks."""
    existing = set(zip(photo_df.subject, photo_df.start_sample, photo_df.end_sample))
    extra = []
    ordered = photo_df.sort_values(["subject", "start_sample"])
    for (sid, dx, fold), g in ordered.groupby(["subject", "diagnosis", "test_fold"]):
        starts = g.start_sample.to_numpy()
        ends = g.end_sample.to_numpy()
        hzs = g.nominal_hz.to_numpy()
        idx = 0
        while idx < len(starts):
            s0, e0, hz = int(starts[idx]), int(ends[idx]), int(hzs[idx])
            while idx + 1 < len(starts) and int(starts[idx + 1]) == e0 and int(hzs[idx + 1]) == hz:
                idx += 1
                e0 = int(ends[idx])
            for pos in range(s0, e0 - N_TIME + 1, stride_samples):
                if (sid, pos, pos + N_TIME) not in existing:
                    extra.append(
                        dict(
                            subject=sid,
                            diagnosis=dx,
                            dataset=PHOTO,
                            start_sample=pos,
                            end_sample=pos + N_TIME,
                            nominal_hz=hz,
                            test_fold=int(fold),
                        )
                    )
            idx += 1
    if not extra:
        return photo_df.iloc[0:0].copy()
    return pd.DataFrame(extra)


def make_alpha_aperiodic_extractor(torch):
    """Preserve canonical Alpha/band ratios while computing harmonic-free 1/f slope and spectral entropy."""
    nn = torch.nn

    class UnifiedSpectralFeatures(nn.Module):
        def __init__(self):
            super().__init__()
            hann = torch.hann_window(N_TIME, periodic=True)
            self.register_buffer("window", hann)
            freqs, clean = harmonic_notch_mask(torch, half_width_hz=0.6)
            masks = []
            for idx, (lo, hi) in enumerate(BAND_EDGES_HZ):
                if idx == len(BAND_EDGES_HZ) - 1:
                    m = (freqs >= lo) & (freqs <= hi)
                else:
                    m = (freqs >= lo) & (freqs < hi)
                masks.append(m.to(torch.float32))
            df = FS / float(N_TIME)
            self.register_buffer("band_mat", torch.stack(masks, dim=1) * df)

            # Aperiodic 1/f fit and entropy exclude narrow SSVEP harmonics only, keeping canonical 10 Hz intact.
            clean_bool = (clean > 0.5) & (freqs >= 2.0) & (freqs <= 40.0)
            self.register_buffer("aperiodic_mask", clean_bool)
            x_logf = torch.log10(freqs[clean_bool])
            xm = x_logf - x_logf.mean()
            w_slope = xm / (xm.pow(2).sum().clamp_min(1e-8))
            self.register_buffer("w_slope", w_slope)
            self.norm_scale = float(FS * (hann.pow(2).sum()))

        def forward(self, x):
            spec = torch.fft.rfft(x * self.window, dim=-1)
            psd = (spec.real.pow(2) + spec.imag.pow(2)) / self.norm_scale
            bp = torch.matmul(psd, self.band_mat).clamp_min(1e-8)
            log_abs = torch.log(bp)
            log_rel = log_abs - torch.log(bp.sum(dim=-1, keepdim=True).clamp_min(1e-8))
            topo_rel = log_abs - log_abs.mean(dim=1, keepdim=True)

            psd_clean = psd[:, :, self.aperiodic_mask].clamp_min(1e-10)
            y_logp = torch.log10(psd_clean)
            slope = torch.matmul(y_logp - y_logp.mean(dim=-1, keepdim=True), self.w_slope).unsqueeze(-1)
            p_norm = psd_clean / psd_clean.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            spec_ent = (-(p_norm * torch.log(p_norm.clamp_min(1e-8))).sum(dim=-1) / np.log(psd_clean.size(-1))).unsqueeze(-1)
            return torch.cat([log_rel, topo_rel, slope, spec_ent], dim=-1)  # (B, 19, 20)

    return UnifiedSpectralFeatures()


def make_unified_model(torch, mode="cdan", bottleneck_dim=64):
    """Build temporal + alpha/aperiodic + Welch imaginary-coherence encoder with 5-domain CDAN head."""
    nn = torch.nn
    F = nn.functional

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
            h = F.gelu(self.gn1(torch.cat([self.k15(xn), self.k45(xn), self.k125(xn)], dim=1)))
            h = F.avg_pool1d(h, 4)
            h = F.gelu(self.gn2(self.spatial(h)))
            h = F.avg_pool1d(h, 4)
            h = F.gelu(self.gn3(self.refine(h)))
            mean_pool = h.mean(dim=-1)
            std_pool = h.var(dim=-1, unbiased=False).add(1e-6).sqrt()
            return self.proj(torch.cat([mean_pool, std_pool], dim=-1))

    class SpectralBranch(nn.Module):
        def __init__(self, out_dim=48):
            super().__init__()
            self.extractor = make_alpha_aperiodic_extractor(torch)
            in_bins = len(BAND_EDGES_HZ) * 2 + 2
            self.per_ch = nn.Conv1d(in_bins, 16, kernel_size=1)
            self.mix = nn.Sequential(
                nn.Flatten(),
                nn.Linear(N_CH * 16, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Dropout(0.25),
            )

        def forward(self, x):
            feat = self.extractor(x).transpose(1, 2)  # (B, 20, 19)
            return self.mix(F.gelu(self.per_ch(feat)))

    class ImaginaryCoherenceBranch(nn.Module):
        """Phase-lagged 4-segment Welch imaginary coherence across Theta (4-8 Hz) and Alpha (8-13 Hz)."""

        def __init__(self, out_dim=32):
            super().__init__()
            seg_len = 500
            self.seg_len = seg_len
            self.seg_step = 166  # 4 segments cover 998 of 1000 samples cleanly.
            self.register_buffer("hann", torch.hann_window(seg_len, periodic=True))
            freqs = torch.fft.rfftfreq(seg_len, d=1.0 / FS)
            self.register_buffer("theta_mask", (freqs >= 4.0) & (freqs < 8.0))
            self.register_buffer("alpha_mask", (freqs >= 8.0) & (freqs <= 13.0))
            iu0, iu1 = torch.triu_indices(N_CH, N_CH, offset=1)
            self.register_buffer("iu0", iu0)
            self.register_buffer("iu1", iu1)
            n_pairs = len(iu0) * 2  # 171 * 2 = 342
            self.net = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(n_pairs, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
            )

        def _band_imcoh(self, spec, mask):
            sb = spec[:, :, :, mask]  # (B, C, S, F_b)
            bsz, nch, nseg, nfr = sb.shape
            re = sb.real.reshape(bsz, nch, nseg * nfr)
            im = sb.imag.reshape(bsz, nch, nseg * nfr)
            # Im((re_i + j im_i)(re_j - j im_j)) = im_i re_j - re_i im_j; cancels 0-lag flicker driving.
            cross_imag = torch.bmm(im, re.transpose(1, 2)) - torch.bmm(re, im.transpose(1, 2))
            diag = (re.pow(2) + im.pow(2)).sum(dim=-1).clamp_min(1e-8)
            denom = torch.sqrt(diag.unsqueeze(2) * diag.unsqueeze(1)).clamp_min(1e-8)
            im_coh = (cross_imag.abs() / denom)[:, self.iu0, self.iu1].clamp(0.0, 0.98)
            return torch.atanh(im_coh)

        def forward(self, x):
            rms = x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-5)
            seg = (x / rms).unfold(-1, self.seg_len, self.seg_step) * self.hann  # (B, C, 4, 500)
            spec = torch.fft.rfft(seg, dim=-1)
            feat = torch.cat([self._band_imcoh(spec, self.theta_mask), self._band_imcoh(spec, self.alpha_mask)], dim=-1)
            return self.net(feat)

    class UnifiedCDANModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.temporal = MultiScaleTemporalBranch(48)
            self.spectral = SpectralBranch(48)
            self.imcoh = ImaginaryCoherenceBranch(32)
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
                nn.Linear(64, N_DOMAINS),
            )

        def encode(self, x):
            zt = self.temporal(x)
            zs = self.spectral(x)
            zc = self.imcoh(x)
            return self.fuse(torch.cat([zt, zs, zc], dim=-1))

        def forward(self, x):
            return self.diagnosis(self.encode(x))

    return UnifiedCDANModel()


def build_cross_freq_partners(target_df):
    """Build fast lookup mapping each target row index to same-subject partner indices (preferring distinct nominal_hz)."""
    partners = {}
    for _, subj_df in target_df.groupby("subject"):
        all_ids = subj_df.index.to_numpy()
        by_hz = {int(hz): g.index.to_numpy() for hz, g in subj_df.groupby("nominal_hz")}
        for row in subj_df.itertuples():
            other_hz = np.concatenate([ids for hz, ids in by_hz.items() if hz != int(row.nominal_hz)]) if len(by_hz) > 1 else all_ids[all_ids != row.Index]
            partners[int(row.Index)] = other_hz if len(other_hz) else np.array([int(row.Index)], dtype=np.int64)
    return partners


def sample_partners(batch_ids, partners, rng):
    """Sample one paired cross-frequency (or alternate-window) partner index per target batch element."""
    out = np.empty(len(batch_ids), dtype=np.int64)
    for k, idx in enumerate(batch_ids):
        cands = partners[int(idx)]
        out[k] = cands[int(rng.integers(len(cands)))]
    return out


def augment_unified_eeg(
    torch,
    x,
    *,
    is_source=True,
    alpha_sim_prob=0.35,
    noise_std=0.05,
    cutout_len=75,
    ch_jitter=0.06,
    alpha_freqs_mask=None,
):
    """Apply label-preserving EEG regularization and gentle Berger Alpha drop during source training."""
    if is_source and alpha_sim_prob > 0 and alpha_freqs_mask is not None:
        apply_alpha = torch.rand(x.size(0), device=x.device) < alpha_sim_prob
        if apply_alpha.any():
            # Gentler 0.45-0.80 scaling preserves AD vs HC Alpha slope while regularizing eyes-open attenuation.
            scale_a = torch.empty(int(apply_alpha.sum()), 1, 1, device=x.device).uniform_(0.45, 0.80)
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
    domain_labels,
    epochs,
    device,
    seed,
    *,
    mode="cdan",
    balanced=True,
    domain_weight=0.5,
    coral_weight=50.0,
    im_weight=0.12,
    cons_weight=0.40,
    proto_weight=0.20,
    lr=5e-4,
    horizon_epochs=MAX_EPOCHS,
    src_per_person=SRC_PER_PERSON,
    tgt_per_person=TGT_PER_PERSON,
    alpha_sim_prob=0.35,
):
    """Train one nested fold or outer checkpoint with 5-domain CDAN + cross-freq consistency."""
    if validation is not None and target is not None and set(target.subject).intersection(validation.subject):
        raise ValueError("Validation subject present in target adaptation data")
    assert (labels[source.index] >= 0).all()
    if target is not None:
        assert (labels[target.index] == -1).all()

    torch.manual_seed(seed)
    source_rng = np.random.default_rng(seed)
    target_rng = np.random.default_rng(seed + 10000)
    partner_rng = np.random.default_rng(seed + 20000)
    model = make_unified_model(torch, mode=mode, bottleneck_dim=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1
    )
    weights = class_weights(torch, source, device, balanced)
    counts = source.drop_duplicates("subject").diagnosis.value_counts().reindex(CLASSES, fill_value=0)
    source_prior = torch.tensor(
        (counts.to_numpy() / max(counts.sum(), 1)), dtype=torch.float32, device=device
    )

    freqs = torch.fft.rfftfreq(N_TIME, d=1.0 / FS).to(device)
    alpha_freqs_mask = ((freqs >= 7.5) & (freqs <= 13.0)).to(torch.float32)

    source_groups = [g.index.to_numpy() for _, g in source.groupby("subject")]
    target_groups = [g.index.to_numpy() for _, g in target.groupby("subject")] if target is not None else None
    target_partners = build_cross_freq_partners(target) if target is not None else None

    proto_bank = torch.zeros(len(CLASSES), 64, device=device)
    proto_ready = False
    history = []

    F = torch.nn.functional

    for epoch in range(epochs):
        model.train()
        src = sample_per_person(source_groups, source_rng, src_per_person)
        tgt = (
            sample_target_matched(target_groups, len(src), target_rng, tgt_per_person)
            if target_groups is not None
            else None
        )
        batches = (len(src) + BATCH - 1) // BATCH
        totals = torch.zeros(6, device=device)

        for step, start in enumerate(range(0, len(src), BATCH)):
            a = src[start : start + BATCH]
            n = len(a)
            progress = (epoch * batches + step) / max(horizon_epochs * batches - 1, 1)
            strength = float(2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0)
            ce = F.cross_entropy

            xs = augment_unified_eeg(
                torch,
                torch.from_numpy(cache[a]).to(device),
                is_source=True,
                alpha_sim_prob=alpha_sim_prob,
                alpha_freqs_mask=alpha_freqs_mask,
            )

            if mode == "source_only":
                zs = model.encode(xs)
                logits_s = model.diagnosis(zs)
                s_loss = ce(logits_s, torch.from_numpy(labels[a]).to(device), weight=weights, label_smoothing=0.05)
                d_loss = c_loss = i_loss = cons_loss = p_loss = torch.zeros((), device=device)
                total_loss = s_loss
            else:
                b1 = tgt[start : start + BATCH]
                b2 = sample_partners(b1, target_partners, partner_rng)
                xt1 = augment_unified_eeg(torch, torch.from_numpy(cache[b1]).to(device), is_source=False, alpha_sim_prob=0.0)
                xt2 = augment_unified_eeg(torch, torch.from_numpy(cache[b2]).to(device), is_source=False, alpha_sim_prob=0.0)

                x_all = torch.cat([xs, xt1, xt2], dim=0)
                z = model.encode(x_all)
                logits = model.diagnosis(z)
                probs = torch.softmax(logits, dim=-1)

                zs, zt1, zt2 = z[:n], z[n : 2 * n], z[2 * n :]
                ls, lt1, lt2 = logits[:n], logits[n : 2 * n], logits[2 * n :]
                ps, pt1, pt2 = probs[:n], probs[n : 2 * n], probs[2 * n :]
                ys = torch.from_numpy(labels[a]).to(device)

                s_loss = ce(ls, ys, weight=weights, label_smoothing=0.05)

                # Update EMA normalized source class centroids for cross-view prototype agreement.
                with torch.no_grad():
                    zs_norm = F.normalize(zs.detach(), dim=-1)
                    batch_cent = torch.zeros_like(proto_bank)
                    present = torch.zeros(len(CLASSES), dtype=torch.bool, device=device)
                    for ci in range(len(CLASSES)):
                        cm = ys == ci
                        if cm.any():
                            batch_cent[ci] = F.normalize(zs_norm[cm].mean(dim=0), dim=-1)
                            present[ci] = True
                    if not proto_ready and present.all():
                        proto_bank.copy_(batch_cent)
                        proto_ready = True
                    elif proto_ready:
                        proto_bank[present] = F.normalize(0.9 * proto_bank[present] + 0.1 * batch_cent[present], dim=-1)

                # 5-way domain alignment on [source, target_1] with equal source/target entropy weight sums.
                z_st = torch.cat([zs, zt1], dim=0)
                p_st = torch.cat([ps, pt1], dim=0).detach()
                z_rev = z_st.detach() - strength * (z_st - z_st.detach())
                if mode == "cdan":
                    dom_in = (z_rev.unsqueeze(2) * p_st.unsqueeze(1)).reshape(2 * n, -1)
                    dom_logits = model.domain(dom_in)
                    ent_w = 1.0 + torch.exp(-entropy_vec(torch, p_st))
                    ws = ent_w[:n] / ent_w[:n].mean().clamp_min(1e-6)
                    wt = ent_w[n:] / ent_w[n:].mean().clamp_min(1e-6)
                    w_dom = 0.5 * torch.cat([ws, wt], dim=0)
                else:
                    dom_logits = model.domain(z_rev)
                    w_dom = torch.full((2 * n,), 0.5, device=device)

                dom_ids = torch.cat(
                    [
                        torch.from_numpy(domain_labels[a]).to(device),
                        torch.from_numpy(domain_labels[b1]).to(device),
                    ],
                    dim=0,
                )
                d_loss = (ce(dom_logits, dom_ids, reduction="none") * w_dom).mean()

                c_loss = 0.5 * (coral_loss(torch, zs, zt1) + coral_loss(torch, zs, zt2))

                # Marginal prior balance emphasized (1.5x) over entropy minimization (0.25x) to avoid FTD under-prediction.
                pt_cat = torch.cat([pt1, pt2], dim=0)
                ent_ind = entropy_vec(torch, pt_cat).mean()
                p_mean = pt_cat.mean(dim=0)
                div_kl = (
                    p_mean * (torch.log(p_mean.clamp_min(1e-8)) - torch.log(source_prior.clamp_min(1e-8)))
                ).sum()
                i_loss = 0.25 * ent_ind + 1.5 * div_kl

                # Same-subject cross-frequency representation + predictive JS consistency.
                cos_cons = (1.0 - F.cosine_similarity(zt1, zt2, dim=-1)).mean()
                p_mid = (0.5 * (pt1 + pt2)).clamp_min(1e-8)
                js_cons = 0.5 * (
                    (pt1 * (torch.log(pt1.clamp_min(1e-8)) - torch.log(p_mid))).sum(dim=-1)
                    + (pt2 * (torch.log(pt2.clamp_min(1e-8)) - torch.log(p_mid))).sum(dim=-1)
                ).mean()
                cons_loss = cos_cons + 2.0 * js_cons

                # Consensus-gated source prototype pseudo-label alignment (active once bank ready & aligned).
                if proto_ready and strength > 0.2:
                    sim1 = F.normalize(zt1.detach(), dim=-1) @ proto_bank.t()
                    sim2 = F.normalize(zt2.detach(), dim=-1) @ proto_bank.t()
                    q_proto = torch.softmax(0.5 * (sim1 + sim2) / 0.15, dim=-1)
                    q_cons = (0.5 * (pt1 + pt2)).detach()
                    agree = (pt1.detach().argmax(-1) == pt2.detach().argmax(-1)) & (q_proto.argmax(-1) == q_cons.argmax(-1))
                    conf = q_cons.max(dim=-1).values > 0.55
                    gate = agree & conf
                    if gate.any():
                        p_loss = 0.5 * (ce(lt1[gate], q_cons.argmax(-1)[gate]) + ce(lt2[gate], q_cons.argmax(-1)[gate]))
                    else:
                        p_loss = torch.zeros((), device=device)
                else:
                    p_loss = torch.zeros((), device=device)

                total_loss = (
                    s_loss
                    + domain_weight * d_loss
                    + (strength * coral_weight) * c_loss
                    + (strength * im_weight) * i_loss
                    + (strength * cons_weight) * cons_loss
                    + (strength * proto_weight) * p_loss
                )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            totals += torch.stack(
                [s_loss.detach(), d_loss.detach(), c_loss.detach(), i_loss.detach(), cons_loss.detach(), p_loss.detach()]
            ) * n

        scheduler.step()
        if validation is not None:
            val_pred, _ = predict_models(torch, [model], cache, validation, device)
            score = recalls(val_pred).mean()
            sl, dl, cl, il, kl, pl = (totals / len(src)).tolist()
            history.append(
                dict(
                    epoch=epoch + 1,
                    balanced_accuracy=score,
                    source_loss=sl,
                    domain_loss=dl,
                    coral_loss=cl,
                    im_loss=il,
                    consistency_loss=kl,
                    proto_loss=pl,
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

    dense_target = dense_photic_rows(photo) if args.dense_photic else photo.iloc[0:0].copy()
    extra = extra_resting_rows(base_data) if args.extra_rest else base_data.iloc[0:0].copy()
    if len(extra):
        assert set(extra.subject).isdisjoint(base_data.subject)
        assert (extra.test_fold == 0).all()

    base_n = len(base_data)
    all_data = pd.concat([base_data, dense_target, extra], ignore_index=True)
    # Track which rows belong to the canonical 73-subject 221-window photic benchmark vs extra/dense additions.
    canonical_photo_mask = np.zeros(len(all_data), dtype=bool)
    canonical_photo_mask[:base_n] = base_data.dataset.eq(PHOTO).to_numpy()
    if len(dense_target):
        idx_arr = np.arange(len(all_data))
        dense_photo_mask = canonical_photo_mask | ((idx_arr >= base_n) & (idx_arr < base_n + len(dense_target)))
    else:
        dense_photo_mask = canonical_photo_mask

    all_photo = all_data.loc[dense_photo_mask].copy()

    # Assert strict participant-disjointness across all 20 inner splits.
    for outer in sorted(base_data.test_fold.unique()):
        dev = all_data[all_data.test_fold.ne(outer) & all_data.dataset.eq(REST)]
        test = all_data[all_data.test_fold.eq(outer)]
        assert set(dev.subject).isdisjoint(test.subject)
        for inner in sorted(base_data[base_data.test_fold.ne(outer)].test_fold.unique()):
            val = dev[dev.test_fold.eq(inner)]
            train = dev[dev.test_fold.ne(inner)]
            adapt = adaptation_rows(all_photo, train[train.subject.isin(base_data.subject)])
            if adapt.test_fold.isin([inner, outer]).any() or set(train.subject).intersection(val.subject):
                raise ValueError("Participant split violation")

    print(
        f"Validated {all_data.subject.nunique()} total participants ({base_data.subject.nunique()} paired + "
        f"{extra.subject.nunique() if len(extra) else 0} extra rest), {len(all_photo)} photic windows "
        f"({len(photo)} canonical + {len(dense_target)} 0.5s overlap), {len(all_data)} total windows.",
        flush=True,
    )
    if not (args.smoke or args.train):
        return

    start = time.perf_counter()
    epochs = 1 if args.smoke else args.max_epochs
    folds = [1] if args.smoke else list(range(1, 6))
    n_seeds = 1 if args.smoke else args.seeds
    mode_tag = "smoke" if args.smoke else "full"
    exp_name = f"unified_{args.mode}"
    if args.extra_rest:
        exp_name += "_extra87"
    out = OUTPUTS / exp_name / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + mode_tag)
    out.mkdir(parents=True)
    print(out, flush=True)

    raw_hashes = verify_raw(all_data)
    labels = pd.Categorical(all_data.diagnosis, categories=CLASSES).codes.astype("int64")
    labels[all_data.dataset.eq(PHOTO).to_numpy()] = -1
    domain_labels = np.array(
        [0 if ds == REST else PHOTIC_DOMAIN_MAP[int(hz)] for ds, hz in zip(all_data.dataset, all_data.nominal_hz)],
        dtype="int64",
    )

    predictions, histories, fold_info = [], [], []
    omission_rows, stability_rows = [], []

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache, channels = build_cache(all_data, Path(tmp) / "windows.bin")
        try:
            for outer in folds:
                fold_start = time.perf_counter()
                dev = all_data[all_data.test_fold.ne(outer) & all_data.dataset.eq(REST)]
                test_canon_mask = all_data.test_fold.eq(outer).to_numpy()

                scores = []
                inner_folds = sorted(base_data[base_data.test_fold.ne(outer)].test_fold.unique())
                for inner in inner_folds[:1] if args.smoke else inner_folds:
                    val = dev[dev.test_fold.eq(inner)]
                    train = dev[dev.test_fold.ne(inner)]
                    tgt = (
                        None
                        if args.mode == "source_only"
                        else adaptation_rows(all_photo, train[train.subject.isin(base_data.subject)])
                    )
                    assert set(train.subject).isdisjoint(val.subject)
                    _, hist = fit_fold(
                        torch, cache, train, tgt, val, labels, domain_labels, epochs, device,
                        SEED + outer * 10 + int(inner),
                        mode=args.mode,
                        balanced=args.balance_classes,
                        domain_weight=args.domain_weight,
                        coral_weight=args.coral_weight,
                        im_weight=args.im_weight,
                        cons_weight=args.cons_weight,
                        proto_weight=args.proto_weight,
                        lr=args.lr,
                        horizon_epochs=args.max_epochs,
                        src_per_person=args.src_per_person,
                        tgt_per_person=args.tgt_per_person,
                        alpha_sim_prob=args.alpha_sim_prob,
                    )
                    histories.extend(dict(outer=outer, inner=int(inner), **r) for r in hist)
                    scores.append([r["balanced_accuracy"] for r in hist])

                smoothed = smooth_scores(scores)
                start_idx = min(args.min_select_epoch, len(smoothed)) - 1
                chosen = start_idx + int(smoothed[start_idx:].argmax()) + 1

                dev_tgt = (
                    None
                    if args.mode == "source_only"
                    else adaptation_rows(all_photo, dev[dev.subject.isin(base_data.subject)])
                )
                seed_models, state_bundle = [], {}
                for s_idx in range(n_seeds):
                    m, _ = fit_fold(
                        torch, cache, dev, dev_tgt, None, labels, domain_labels, chosen, device,
                        SEED + outer * 100 + s_idx,
                        mode=args.mode,
                        balanced=args.balance_classes,
                        domain_weight=args.domain_weight,
                        coral_weight=args.coral_weight,
                        im_weight=args.im_weight,
                        cons_weight=args.cons_weight,
                        proto_weight=args.proto_weight,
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
                    "eyes_closed": all_data[test_canon_mask & all_data.dataset.eq(REST).to_numpy()],
                    "photic": all_data[test_canon_mask & canonical_photo_mask],
                    "eyes_closed_matched": matched[matched.test_fold.eq(outer)],
                }
                if len(dense_target):
                    conditions["photic_dense"] = all_data[test_canon_mask & dense_photo_mask]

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
        dense_photic_stride250=args.dense_photic,
        source_participants=int(all_data[all_data.dataset.eq(REST)].subject.nunique()),
        extra_rest_subjects=sorted(extra.subject.unique().tolist()) if len(extra) else [],
        folds=fold_info,
        min_select_epoch=args.min_select_epoch,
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
        domain_classes=N_DOMAINS,
        domain_weight=args.domain_weight if args.mode != "source_only" else 0.0,
        coral_weight=args.coral_weight if args.mode != "source_only" else 0.0,
        im_weight=args.im_weight if args.mode != "source_only" else 0.0,
        consistency_weight=args.cons_weight if args.mode != "source_only" else 0.0,
        prototype_weight=args.proto_weight if args.mode != "source_only" else 0.0,
        alpha_sim_prob=args.alpha_sim_prob,
        harmonics_masked_aperiodic_hz=HARMONICS_HZ,
        spectral_bands_hz=BAND_EDGES_HZ,
        norm="Alpha-intact RMS + GroupNorm(temporal) + non-harmonic 1/f+entropy + 4-seg Welch ImCoh",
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
            for p in [*FILES, Path("scripts/train_source_cnn.py"), Path("scripts/train_dann.py"), Path("scripts/check_window_stability.py"), Path("scripts/train_spectral_cdan.py"), Path("scripts/train_connectivity_cdan.py"), Path("scripts/train_unified_cdan.py")]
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
    parser.add_argument("--extra-rest", action="store_true", help="Include the 14 resting-only ds004504 subjects.")
    parser.add_argument("--no-dense-photic", dest="dense_photic", action="store_false", help="Disable 0.5 s overlapping target windows.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--min-select-epoch", type=int, default=MIN_SELECT_EPOCH)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--src-per-person", type=int, default=SRC_PER_PERSON)
    parser.add_argument("--tgt-per-person", type=int, default=TGT_PER_PERSON)
    parser.add_argument("--domain-weight", type=float, default=0.5)
    parser.add_argument("--coral-weight", type=float, default=50.0)
    parser.add_argument("--im-weight", type=float, default=0.12)
    parser.add_argument("--cons-weight", type=float, default=0.40)
    parser.add_argument("--proto-weight", type=float, default=0.20)
    parser.add_argument("--alpha-sim-prob", type=float, default=0.35)
    parser.add_argument("--no-balance-classes", dest="balance_classes", action="store_false")
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
