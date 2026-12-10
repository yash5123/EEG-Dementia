"""Blinded signal-quality audit across all 73 paired photic EEG recordings.

Generates uniform multi-panel diagnostic figures and quantitative quality metrics
indexed strictly by shuffled blind IDs (P01..P73) without reading diagnosis,
fold assignment, or any model predictions. Saves an unblinding key separately
for post-audit analysis after visual review is locked.
"""
import argparse
import math
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "eeg_dementia_mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import periodogram

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_photic_coverage import condition_intervals
from eeg_signal import FS, GUARD, prepare_signal, read_signal
from train_bandpower_baseline import PHOTO, ROOT, TABLES

DATA = ROOT / "data"
RESULTS = ROOT / "results"

OUT_DIR = RESULTS / "photic_blinded_audit"
TRACE_CHANNELS = ["Fp1", "Fp2", "F7", "F8", "T3", "T4", "O1", "O2"]
LATERAL_CHANNELS = ["F7", "F8", "T3", "T4", "T5", "T6"]
FRONTAL_CHANNELS = ["Fp1", "Fp2"]
POSTERIOR_CHANNELS = ["O1", "O2", "P3", "P4"]
OCCIPITAL_CHANNELS = ["O1", "O2"]
HZ_COLORS = {
    3: "#4c72b0",
    5: "#55a868",
    7: "#8172b3",
    10: "#c44e52",
    15: "#dd8452",
    20: "#937860",
    25: "#da8bc3",
    30: "#17becf",
}
NOTE_TOKENS = (
    "eye movement", "muscle", "cough", "head movement", "mouth movement",
    "swallowing", "speech", "tinagma", "cal", "reset", "closed eyes",
)


def load_blinded_inputs():
    """Load strictly non-diagnostic manifests for the 73 paired participants."""
    pw = pd.read_csv(
        TABLES / "paired_windows.csv",
        usecols=["subject", "dataset", "start_sample", "end_sample", "nominal_hz"],
    )
    paired_subjects = sorted(pw.loc[pw["dataset"] == PHOTO, "subject"].unique().tolist())
    assert len(paired_subjects) == 73, f"Expected 73 paired subjects, got {len(paired_subjects)}"

    packed = pd.read_csv(
        RESULTS / "photic_coverage" / "packed_candidates.csv",
        usecols=["subject", "start_sample", "end_sample", "nominal_hz"],
    )
    packed = packed[packed["subject"].isin(paired_subjects)].sort_values(
        ["subject", "start_sample"]
    ).reset_index(drop=True)
    assert len(packed) == 255 and packed["subject"].nunique() == 73

    intervals = pd.read_csv(
        RESULTS / "photic_coverage" / "verified_intervals.csv",
        usecols=[
            "subject", "start_sample", "end_sample", "eye_state", "hz", "seconds",
            "eligible", "short_interval_seconds", "guard_lost_seconds",
            "amplitude_lost_seconds", "passing_starts", "grid", "packed",
        ],
    )
    intervals = intervals[intervals["subject"].isin(paired_subjects)].copy()

    records = pd.read_csv(
        TABLES / "recordings.csv",
        usecols=["dataset", "source", "subject", "path", "n_samples"],
    )
    records = records[
        (records["dataset"] == PHOTO)
        & (records["source"] == "raw")
        & (records["subject"].isin(paired_subjects))
    ].set_index("subject")

    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    suspects = pd.read_csv(
        TABLES / "suspect_intervals.csv",
        usecols=["dataset", "source", "subject", "kind", "channel", "start_sample", "end_sample"],
    )
    suspects = suspects[(suspects["dataset"] == PHOTO) & (suspects["source"] == "raw")].copy()

    rng = np.random.default_rng(20261210)
    shuffled = np.array(paired_subjects, dtype=object)[rng.permutation(len(paired_subjects))]
    key_df = pd.DataFrame({
        "blind_id": [f"P{i + 1:02d}" for i in range(len(shuffled))],
        "subject": shuffled,
    })
    return key_df, packed, intervals, records, overlaps, suspects


def longest_const_run(arr_1d: np.ndarray, tol: float = 1e-6) -> int:
    """Return longest consecutive sample run with near-zero sample-to-sample change."""
    if arr_1d.size < 2:
        return 1
    same = np.abs(np.diff(arr_1d)) <= tol
    best = 0
    cur = 0
    for flag in same:
        if flag:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best + 1 if best > 0 else 1


def band_power(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float, exclude_hz=()) -> np.ndarray:
    """Integrate PSD over [lo, hi], optionally excluding +/-1.5 Hz around target harmonics."""
    df = float(freqs[1] - freqs[0])
    mask = (freqs >= lo) & (freqs <= hi)
    for h in exclude_hz:
        if h > 0:
            mask &= np.abs(freqs - h) > 1.5
    if not np.any(mask):
        return np.zeros(psd.shape[:-1], dtype=float)
    return psd[..., mask].sum(axis=-1) * df


def snr_at_hz(freqs: np.ndarray, spectrum_1d: np.ndarray, target_hz: float) -> float:
    """Compute dB SNR at target_hz relative to neighboring +/-1.0 and +/-1.5 Hz bins."""
    if target_hz <= 1.5 or target_hz > float(freqs[-1]) - 1.5:
        return np.nan
    idx = int(np.argmin(np.abs(freqs - target_hz)))
    offsets = np.array([-3, -2, 2, 3], dtype=int)
    ref_idx = idx + offsets
    ref_idx = ref_idx[(ref_idx >= 1) & (ref_idx < len(freqs))]
    if ref_idx.size == 0:
        return np.nan
    sig = max(float(spectrum_1d[idx]), 1e-20)
    noise = max(float(spectrum_1d[ref_idx].mean()), 1e-20)
    return float(10.0 * np.log10(sig / noise))


def extract_participant_data(blind_id: str, subject: str, p_windows: pd.DataFrame,
                             p_intervals: pd.DataFrame, rec, overlap_row,
                             suspect_rows: pd.DataFrame):
    """Compute blind metrics and traces for one participant without touching diagnosis."""
    _, raw, ch_names = read_signal(rec)
    overlap = overlap_row.copy()
    if overlap.classification == "candidate_only":
        for prefix in ("closed", "photo"):
            overlap[prefix + "_end_seconds"] = overlap[prefix + "_start_seconds"]

    _, masks, bad, filtered = prepare_signal(raw, overlap, suspect_rows, True, guard=GUARD)
    car = filtered - filtered.mean(axis=0, keepdims=True)

    ev_path = DATA / str(rec.path).replace("_eeg.set", "_events.tsv")
    events, _, _ = condition_intervals(ev_path, int(rec.n_samples))
    ev_types = events["trial_type"].astype(str).str.strip()
    pulse_samples = np.sort(
        events.loc[ev_types.str.contains("mark", case=False, na=False), "sample"].to_numpy(dtype=int)
    )
    closed_samples = events.loc[ev_types.str.contains("closed eyes", case=False, na=False), "sample"].to_numpy(dtype=int)
    note_events = events[ev_types.str.lower().apply(lambda t: any(tok in t for tok in NOTE_TOKENS))].copy()

    ch_idx = {c: i for i, c in enumerate(ch_names)}
    fp_idx = [ch_idx[c] for c in FRONTAL_CHANNELS]
    lat_idx = [ch_idx[c] for c in LATERAL_CHANNELS]
    post_idx = [ch_idx[c] for c in POSTERIOR_CHANNELS]
    occ_idx = [ch_idx[c] for c in OCCIPITAL_CHANNELS]

    win_rows = []
    win_traces = []
    win_spectra = []
    bad_idx = np.flatnonzero(bad)

    for w_ord, row in enumerate(p_windows.itertuples(), start=1):
        s0, s1, hz = int(row.start_sample), int(row.end_sample), int(row.nominal_hz)
        raw_w = raw[:, s0:s1]
        car_w = car[:, s0:s1]
        bad_frac = float(bad[s0:s1].mean())
        if bad_idx.size > 0:
            left_gap = int(s0 - bad_idx[bad_idx < s0].max()) if np.any(bad_idx < s0) else 999999
            right_gap = int(bad_idx[bad_idx >= s1].min() - s1) if np.any(bad_idx >= s1) else 999999
            nearest_bad_s = float(min(left_gap, right_gap) / FS)
        else:
            nearest_bad_s = 999.0

        # Spectral analysis on CAR microvolts
        freqs, psd = periodogram(car_w, fs=FS, window="hann", axis=-1)
        occ_psd = psd[occ_idx].mean(axis=0)

        # Residual blink metrics
        fp_ptp = float(np.ptp(car_w[fp_idx], axis=-1).max())
        fp_delta_rms = float(np.sqrt(band_power(freqs, psd[fp_idx], 0.5, 4.0).mean()))
        post_delta_rms = float(np.sqrt(band_power(freqs, psd[post_idx], 0.5, 4.0).mean()))
        fp_post_delta_ratio = float((fp_delta_rms ** 2) / max(post_delta_rms ** 2, 1e-12))

        # High-frequency EMG metrics (excluding flash harmonics +/-1.5 Hz)
        harm = (float(hz), float(2 * hz))
        hf_noharm = band_power(freqs, psd, 20.0, 45.0, exclude_hz=harm)
        lf_power = band_power(freqs, psd, 4.0, 15.0, exclude_hz=harm)
        emg_ratio_all = hf_noharm / np.maximum(lf_power, 1e-12)
        emg_rms_all = np.sqrt(hf_noharm)
        lat_emg_ratio = float(emg_ratio_all[lat_idx].max())
        lat_emg_rms = float(emg_rms_all[lat_idx].max())
        max_emg_ratio = float(emg_ratio_all.max())
        max_emg_rms = float(emg_rms_all.max())

        # Clipping / jump / flatline metrics on raw .set
        raw_max_abs = float(np.abs(raw_w).max())
        raw_max_step = float(np.abs(np.diff(raw_w, axis=-1)).max())
        raw_const_run = int(max(longest_const_run(raw_w[c]) for c in range(raw_w.shape[0])))
        min_ch_std = float(raw_w.std(axis=-1).min())

        # Event alignment & pulse timing inside window [s0, s1)
        w_pulses = pulse_samples[(pulse_samples >= s0) & (pulse_samples < s1)]
        expected_pulses = 2.0 * hz
        pulse_count_err = abs(len(w_pulses) - expected_pulses)
        if w_pulses.size >= 2:
            diffs = np.diff(w_pulses)
            exp_ipi = FS / float(hz)
            med_hz = float(FS / np.median(diffs))
            ipi_max_rel_err = float(np.abs(diffs - exp_ipi).max() / exp_ipi)
            lead_gap = float((w_pulses[0] - s0) / exp_ipi)
            tail_gap = float((s1 - w_pulses[-1]) / exp_ipi)
        else:
            med_hz = np.nan
            ipi_max_rel_err = 9.99
            lead_gap = 9.99
            tail_gap = 9.99

        if closed_samples.size > 0:
            min_closed_dist_s = float(min(abs(c - s0) if c < s0 else (0.0 if c < s1 else c - s1) for c in closed_samples) / FS)
        else:
            min_closed_dist_s = 999.0

        nearby_notes = note_events[(note_events["sample"] >= s0 - 500) & (note_events["sample"] <= s1 + 500)]
        nearby_note_str = "|".join(sorted(set(nearby_notes["trial_type"].astype(str).str.strip().tolist())))

        iv_match = p_intervals[(p_intervals["start_sample"] <= s0) & (p_intervals["end_sample"] >= s1)]
        iv_eye_state = str(iv_match.iloc[0]["eye_state"]) if len(iv_match) > 0 else "missing"
        iv_eligible = bool(iv_match.iloc[0]["eligible"]) if len(iv_match) > 0 else False

        snr_f = snr_at_hz(freqs, occ_psd, float(hz))
        snr_2f = snr_at_hz(freqs, occ_psd, float(2 * hz))

        win_rows.append({
            "blind_id": blind_id,
            "window_order": w_ord,
            "start_sample": s0,
            "end_sample": s1,
            "nominal_hz": hz,
            "bad_sample_frac": bad_frac,
            "nearest_bad_gap_s": nearest_bad_s,
            "fp_ptp_uv": fp_ptp,
            "fp_delta_rms_uv": fp_delta_rms,
            "post_delta_rms_uv": post_delta_rms,
            "fp_post_delta_ratio": fp_post_delta_ratio,
            "lat_emg_ratio": lat_emg_ratio,
            "lat_emg_rms_uv": lat_emg_rms,
            "max_emg_ratio": max_emg_ratio,
            "max_emg_rms_uv": max_emg_rms,
            "raw_max_abs_uv": raw_max_abs,
            "raw_max_step_uv": raw_max_step,
            "raw_const_run_samples": raw_const_run,
            "raw_min_ch_std_uv": min_ch_std,
            "pulses_observed": int(w_pulses.size),
            "pulses_expected": expected_pulses,
            "pulse_count_abs_err": float(pulse_count_err),
            "pulse_median_hz": med_hz,
            "ipi_max_rel_err": ipi_max_rel_err,
            "edge_gap_ratio": float(max(lead_gap, tail_gap)),
            "dist_to_closed_eyes_s": min_closed_dist_s,
            "interval_eye_state": iv_eye_state,
            "interval_eligible": iv_eligible,
            "nearby_notes": nearby_note_str,
            "occ_snr_f_db": snr_f,
            "occ_snr_2f_db": snr_2f,
        })
        win_traces.append({
            "hz": hz,
            "raw": raw_w,
            "car": car_w,
            "rel_pulses": (w_pulses - s0) / float(FS),
        })
        win_spectra.append((hz, freqs, occ_psd))

    win_df = pd.DataFrame(win_rows)
    elig_s = float(p_intervals.loc[p_intervals["eligible"] == True, "seconds"].sum())
    tot_block_s = float(p_intervals["seconds"].sum())
    guard_lost_s = float(p_intervals["guard_lost_seconds"].sum())
    amp_lost_s = float(p_intervals["amplitude_lost_seconds"].sum())
    short_lost_s = float(p_intervals["short_interval_seconds"].sum())

    all_notes = sorted({n for s in win_df["nearby_notes"] if s for n in s.split("|")})
    hz_list = sorted(win_df["nominal_hz"].unique().tolist())

    # Objective rule flags (standardized across all 73 participants)
    flag_residual_blinks = bool(
        (win_df["fp_ptp_uv"].max() >= 90.0)
        or ((win_df["fp_ptp_uv"].max() >= 70.0) and (win_df["fp_post_delta_ratio"].max() >= 2.0))
    )
    flag_muscle_emg = bool(
        (win_df["lat_emg_ratio"].max() >= 0.45)
        or (win_df["lat_emg_rms_uv"].max() >= 12.0)
    )
    flag_clip_or_flat = bool(
        (win_df["raw_const_run_samples"].max() >= 3)
        or (win_df["raw_min_ch_std_uv"].min() < 1.0)
        or (win_df["raw_max_step_uv"].max() >= 120.0)
        or (win_df["bad_sample_frac"].max() > 0.0)
    )
    flag_event_align = bool(
        (win_df["pulses_observed"].min() < 2)
        or (win_df["ipi_max_rel_err"].max() > 0.15)
        or (win_df["pulse_count_abs_err"].max() > 2.5)
        or (win_df["dist_to_closed_eyes_s"].min() < 1.0)
        or any("closed" in n.lower() or "cal" in n.lower() or "reset" in n.lower() for n in all_notes)
    )

    summary = {
        "blind_id": blind_id,
        "accepted_windows": int(len(win_df)),
        "accepted_seconds": float(2.0 * len(win_df)),
        "eligible_open_eye_seconds": elig_s,
        "total_photic_block_seconds": tot_block_s,
        "short_interval_lost_seconds": short_lost_s,
        "guard_lost_seconds": guard_lost_s,
        "amp_lost_seconds": amp_lost_s,
        "distinct_hz_count": int(len(hz_list)),
        "hz_sequence": ",".join(str(x) for x in win_df["nominal_hz"].tolist()),
        "fp_max_ptp_uv": float(win_df["fp_ptp_uv"].max()),
        "fp_med_ptp_uv": float(win_df["fp_ptp_uv"].median()),
        "fp_max_delta_rms_uv": float(win_df["fp_delta_rms_uv"].max()),
        "fp_post_delta_ratio_max": float(win_df["fp_post_delta_ratio"].max()),
        "lat_emg_ratio_max": float(win_df["lat_emg_ratio"].max()),
        "lat_emg_rms_max_uv": float(win_df["lat_emg_rms_uv"].max()),
        "max_emg_rms_max_uv": float(win_df["max_emg_rms_uv"].max()),
        "raw_max_abs_uv": float(win_df["raw_max_abs_uv"].max()),
        "raw_max_step_uv": float(win_df["raw_max_step_uv"].max()),
        "raw_const_run_max": int(win_df["raw_const_run_samples"].max()),
        "raw_min_ch_std_uv": float(win_df["raw_min_ch_std_uv"].min()),
        "nearest_bad_gap_s_min": float(win_df["nearest_bad_gap_s"].min()),
        "pulse_count_err_max": float(win_df["pulse_count_abs_err"].max()),
        "ipi_max_rel_err_max": float(win_df["ipi_max_rel_err"].max()),
        "dist_to_closed_eyes_s_min": float(win_df["dist_to_closed_eyes_s"].min()),
        "occ_snr_f_mean_db": float(win_df["occ_snr_f_db"].mean()),
        "occ_snr_f_min_db": float(win_df["occ_snr_f_db"].min()),
        "occ_snr_2f_mean_db": float(win_df["occ_snr_2f_db"].mean()),
        "nearby_notes": "|".join(all_notes),
        "flag_residual_blinks": flag_residual_blinks,
        "flag_muscle_emg": flag_muscle_emg,
        "flag_clip_or_flat": flag_clip_or_flat,
        "flag_event_alignment": flag_event_align,
        "any_artifact_flag": bool(flag_residual_blinks or flag_muscle_emg or flag_clip_or_flat or flag_event_align),
    }
    return summary, win_df, win_traces, win_spectra, ch_idx


def render_participant_card(axes, summary: dict, win_traces: list, win_spectra: list,
                            ch_idx: dict, *, compact: bool = False):
    """Render Raw traces, Filtered CAR traces, and O1/O2 spectra for one blind_id."""
    ax_raw, ax_car, ax_psd = axes
    trace_idxs = [ch_idx[c] for c in TRACE_CHANNELS]
    n_win = len(win_traces)
    total_sec = 2.0 * n_win
    raw_step = 180.0
    car_step = 85.0

    for w_i, wt in enumerate(win_traces):
        t = np.arange(1000, dtype=float) / FS + 2.0 * w_i
        hz = wt["hz"]
        color = HZ_COLORS.get(hz, "#333333")
        raw_seg = wt["raw"][trace_idxs]
        car_seg = wt["car"][trace_idxs]

        # Center raw per channel per window so DC offset does not overlap channels, preserving true AC swing.
        raw_centered = raw_seg - np.median(raw_seg, axis=-1, keepdims=True)
        for ch_pos in range(len(TRACE_CHANNELS)):
            y_base = (len(TRACE_CHANNELS) - 1 - ch_pos) * raw_step
            ax_raw.plot(t, np.clip(raw_centered[ch_pos], -150, 150) + y_base, color="#222222", lw=0.45)
            ax_car.plot(t, np.clip(car_seg[ch_pos], -80, 80) + (len(TRACE_CHANNELS) - 1 - ch_pos) * car_step,
                        color="#1f4e78", lw=0.45)

        if w_i > 0:
            for ax in (ax_raw, ax_car):
                ax.axvline(2.0 * w_i, color="#888888", ls="--", lw=0.7)

        # Stimulus frequency badge at top of Raw plot & pulse ticks at bottom
        ax_raw.text(2.0 * w_i + 1.0, len(TRACE_CHANNELS) * raw_step - 15, f"{hz}Hz",
                    ha="center", va="top", fontsize=6.5 if compact else 8,
                    color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc=color, ec="none", alpha=0.9))
        if wt["rel_pulses"].size > 0:
            pt = wt["rel_pulses"] + 2.0 * w_i
            ax_raw.plot(pt, np.full_like(pt, -raw_step * 0.52), "|", color=color, ms=4.5, mew=0.9)

    for ax, step, title in (
        (ax_raw, raw_step, "Raw (.set, centered) + pulses"),
        (ax_car, car_step, "Filtered CAR (0.5-45 Hz)"),
    ):
        ax.set_xlim(0.0, max(total_sec, 2.0))
        ax.set_ylim(-step * 0.75, (len(TRACE_CHANNELS) - 0.15) * step)
        ax.set_yticks([(len(TRACE_CHANNELS) - 1 - i) * step for i in range(len(TRACE_CHANNELS))])
        ax.set_yticklabels(TRACE_CHANNELS, fontsize=5.5 if compact else 7)
        ax.tick_params(axis="x", labelsize=5.5 if compact else 7, length=2)
        ax.set_title(title, fontsize=6.5 if compact else 8.5, pad=2, loc="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax_car.set_xlabel("Concatenated accepted window time (s)", fontsize=5.5 if compact else 7.5, labelpad=1)

    # Posterior O1/O2 spectra grouped by stimulus frequency
    by_hz = {}
    for hz, freqs, occ_psd in win_spectra:
        by_hz.setdefault(hz, []).append((freqs, occ_psd))
    for hz, items in sorted(by_hz.items()):
        freqs = items[0][0]
        mean_psd = np.mean([x[1] for x in items], axis=0)
        sel = (freqs >= 1.0) & (freqs <= 45.0)
        color = HZ_COLORS.get(hz, "#333333")
        ax_psd.plot(freqs[sel], np.log10(np.maximum(mean_psd[sel], 1e-12)),
                    color=color, lw=1.0, label=f"{hz}Hz (n={len(items)})")
        ax_psd.axvline(float(hz), color=color, ls="--", lw=0.8, alpha=0.8)
        if 2 * hz <= 44.0:
            ax_psd.axvline(float(2 * hz), color=color, ls=":", lw=0.7, alpha=0.6)

    ax_psd.set_xlim(1.0, 45.0)
    ax_psd.set_ylim(-2.5, 2.8)
    ax_psd.set_title(
        f"O1/O2 PSD | Fp={summary['fp_max_ptp_uv']:.0f}uV EMG={summary['lat_emg_ratio_max']:.2f} "
        f"Max|R|={summary['raw_max_abs_uv']:.0f}uV SNR={summary['occ_snr_f_mean_db']:.1f}dB",
        fontsize=6.0 if compact else 8.0, pad=2, loc="left",
    )
    ax_psd.set_xlabel("Hz", fontsize=5.5 if compact else 7.5, labelpad=1)
    ax_psd.set_ylabel("log10 PSD", fontsize=5.5 if compact else 7.5, labelpad=1)
    ax_psd.tick_params(labelsize=5.5 if compact else 7, length=2)
    ax_psd.legend(loc="upper right", fontsize=5.2 if compact else 6.8, frameon=True, ncol=2)
    ax_psd.spines["top"].set_visible(False)
    ax_psd.spines["right"].set_visible(False)


def save_individual_plot(out_path: Path, summary: dict, win_traces: list, win_spectra: list, ch_idx: dict):
    """Save single-participant standardized PNG."""
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.4), gridspec_kw={"height_ratios": [1.1, 1.1, 0.9]})
    render_participant_card(axes, summary, win_traces, win_spectra, ch_idx, compact=False)
    fig.suptitle(
        f"{summary['blind_id']} | Accepted: {summary['accepted_windows']}w ({summary['accepted_seconds']:.0f}s) | "
        f"Eligible open-eye: {summary['eligible_open_eye_seconds']:.1f}s / {summary['total_photic_block_seconds']:.1f}s block",
        fontsize=9.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def save_contact_sheets(cards: list, sheets_dir: Path, per_sheet: int = 6):
    """Save 6-participant contact sheets (3 cols x 2 cards) for complete blinded visual review."""
    sheets_dir.mkdir(parents=True, exist_ok=True)
    n_sheets = math.ceil(len(cards) / per_sheet)
    for s_idx in range(n_sheets):
        chunk = cards[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        fig = plt.figure(figsize=(16.5, 11.5))
        outer = fig.add_gridspec(2, 3, hspace=0.28, wspace=0.18, top=0.93, bottom=0.04, left=0.04, right=0.98)
        for pos, card in enumerate(chunk):
            r, c = divmod(pos, 3)
            inner = outer[r, c].subgridspec(3, 1, hspace=0.42, height_ratios=[1.05, 1.05, 0.85])
            axes = [fig.add_subplot(inner[0]), fig.add_subplot(inner[1]), fig.add_subplot(inner[2])]
            s = card["summary"]
            render_participant_card(axes, s, card["traces"], card["spectra"], card["ch_idx"], compact=True)
            axes[0].text(
                0.0, 1.19,
                f"{s['blind_id']} | {s['accepted_windows']}w ({s['accepted_seconds']:.0f}s acc / "
                f"{s['eligible_open_eye_seconds']:.1f}s elig / {s['total_photic_block_seconds']:.1f}s blk)",
                transform=axes[0].transAxes, fontsize=7.6, fontweight="bold", ha="left", va="bottom",
            )
        fig.suptitle(
            f"Blinded Photic EEG Signal Audit Sheet {s_idx + 1}/{n_sheets} "
            f"({chunk[0]['summary']['blind_id']}..{chunk[-1]['summary']['blind_id']})",
            fontsize=11, fontweight="bold", y=0.975,
        )
        fig.savefig(sheets_dir / f"sheet_{s_idx + 1:02d}.png", dpi=135)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-individual", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plots_dir = OUT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir = OUT_DIR / "review_sheets"

    key_df, packed, intervals, records, overlaps, suspects = load_blinded_inputs()
    # Persist key silently; do not print subject IDs in Stage 1 outputs.
    key_df.to_csv(OUT_DIR / "unblinding_key.csv", index=False)

    summaries = []
    win_frames = []
    cards = []

    for row in key_df.itertuples():
        sid = row.subject
        bid = row.blind_id
        p_win = packed[packed["subject"] == sid].sort_values("start_sample").reset_index(drop=True)
        p_iv = intervals[intervals["subject"] == sid].sort_values("start_sample").reset_index(drop=True)
        p_susp = suspects[suspects["subject"] == sid]
        summary, wdf, traces, spec, ch_idx = extract_participant_data(
            bid, sid, p_win, p_iv, records.loc[sid], overlaps.loc[sid], p_susp
        )
        summaries.append(summary)
        win_frames.append(wdf)
        cards.append({"summary": summary, "traces": traces, "spectra": spec, "ch_idx": ch_idx})
        if not args.skip_individual:
            save_individual_plot(plots_dir / f"{bid}.png", summary, traces, spec, ch_idx)

    save_contact_sheets(cards, sheets_dir, per_sheet=6)

    sum_df = pd.DataFrame(summaries)
    win_all_df = pd.concat(win_frames, ignore_index=True)
    assert len(sum_df) == 73 and len(win_all_df) == 255
    sum_df.to_csv(OUT_DIR / "blinded_metrics.csv", index=False)
    win_all_df.to_csv(OUT_DIR / "blinded_windows.csv", index=False)

    print(f"Generated blinded plots and metrics for {len(sum_df)} participants ({len(win_all_df)} windows) in {OUT_DIR}")
    print("Blinded aggregate flag counts:")
    for col in ("flag_residual_blinks", "flag_muscle_emg", "flag_clip_or_flat", "flag_event_alignment", "any_artifact_flag"):
        print(f"  {col}: {int(sum_df[col].sum())} / {len(sum_df)}")
    print("Blinded metric quantiles (min / p25 / p50 / p75 / max):")
    for col in ("fp_max_ptp_uv", "fp_post_delta_ratio_max", "lat_emg_ratio_max", "lat_emg_rms_max_uv",
                "raw_max_abs_uv", "raw_max_step_uv", "raw_const_run_max", "ipi_max_rel_err_max",
                "occ_snr_f_mean_db", "eligible_open_eye_seconds", "accepted_seconds"):
        q = sum_df[col].quantile([0.0, 0.25, 0.5, 0.75, 1.0]).to_numpy()
        print(f"  {col}: {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f} / {q[3]:.3f} / {q[4]:.3f}")


if __name__ == "__main__":
    main()
