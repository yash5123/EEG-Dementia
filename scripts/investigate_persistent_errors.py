"""Local, post-hoc analysis of frozen predictions and raw EEG. No fitting or exclusions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import periodogram
from scipy.stats import rankdata, false_discovery_control

import analyze_emg_complementarity as emg
from analyze_emg_complementarity import C, NEW, OLD, PRIMARY, ROOT, digest, require
from audit_photic_recovery import (
    FS,
    TABLES,
    PHOTO,
    REST,
    PACKED,
    CHANNELS,
    clean_window,
    tests,
    overlap_for,
    intervals,
    NOTES,
    event_mask,
    checksum,
    read_signal,
)
from eeg_signal import prepare_signal

OUT = ROOT / "supporting_materials/outputs/persistent_errors"
CDAN = ROOT / "results/recovery_connectivity_cdan_1600ms/20261214T055807040164Z_full"
LOSO = ROOT / "results/loso_comparison/20261212T065458497584Z_full/participant_predictions.csv"
BLIND = ROOT / "results/photic_blinded_audit/unblinded_participant_table.csv"
MANIFESTS = {
    a: TABLES / ("paired_1.6s" + suffix + ".csv") for a, suffix in [("strict", "_strict"), ("standard", "")]
}
NAMES = ["original", "strict", "standard", "cdan_strict", "cdan_standard"]
FUSION = "original_strict"


def features(y, hz):
    car = y.astype(float) - y.mean(0, dtype=float)
    freq, psd = periodogram(car, fs=FS, window="hann", axis=1, nfft=1000)

    def band(lo, hi):
        return psd[:, (freq >= lo) & (freq < hi)].mean(0).sum() * 0.5

    bins = np.fft.rfftfreq(car.shape[1], 1 / FS)
    mask = np.min(abs(bins[:, None] - np.arange(5, 46, 5)), axis=1) > max(0.6, FS / car.shape[1])
    z = np.fft.irfft(np.fft.rfft(car) * mask, n=car.shape[1])
    pairs = np.triu_indices(19, 1)
    corr = np.corrcoef(z)[pairs]
    raw_corr = np.corrcoef(car)[pairs]
    out = dict(
        alpha=band(8, 13) / band(2, 35),
        slow=band(2, 8) / band(2, 35),
        power=band(2, 35),
        corr=np.abs(corr).mean(),
        corr_plain=np.abs(raw_corr).mean(),
        frontal=np.ptp(car[:2], axis=1).max(),
        line=band(49, 51.5) / band(2, 35),
    )
    if hz:
        idx = int(hz * 2)
        occ = psd[8:10].mean(0)
        out["driving"] = 10 * np.log10(
            max(occ[idx], 1e-20) / max(occ[idx + np.array([-6, -4, 4, 6])].mean(), 1e-20)
        )
        keep = (freq >= 20) & (freq <= 35)
        for h in range(int(hz), 36, int(hz)):
            keep &= abs(freq - h) > 1.5
        out["lateral_rms"] = np.sqrt(psd[10:16, keep].sum(1) * 0.5).max()
    return out


def manifests(f):
    m = {k: pd.read_csv(v) for k, v in MANIFESTS.items()}
    old = pd.read_csv(PACKED)
    old = old[old.subject.isin(f.index)].copy()
    counts = old.groupby("subject").nominal_hz.agg(["size", "nunique"])
    pred = (
        pd.read_csv(OLD / "participant_predictions.csv")
        .query("condition==@PRIMARY")
        .set_index("subject")
        .sort_index()
    )
    require(
        counts["size"].eq(pred.windows).all() and counts["nunique"].eq(pred.rates).all(),
        "Original exposures",
    )
    cols = ["subject", "start_sample", "end_sample", "nominal_hz"]
    multi = old[old.subject.map(counts["size"]) > 1]
    omitted = pd.read_csv(OLD / "window_omissions.csv")
    pd.testing.assert_frame_equal(
        multi[cols].sort_values(cols).reset_index(drop=True),
        omitted[cols].sort_values(cols).reset_index(drop=True),
    )
    old["support_start"] = old.start_sample
    old["support_end"] = old.end_sample
    old["dataset"] = PHOTO
    rest = []
    for _, g in m["strict"].query("dataset==@REST").groupby("subject"):
        require(len(g) >= 20, "Too little rest")
        rest.append(g.iloc[np.linspace(0, len(g) - 1, 20, dtype=int)])
    parts = [old.assign(method="original"), pd.concat(rest).assign(method="rest")]
    for k, frame in m.items():
        parts.append(frame[frame.dataset == PHOTO].assign(method=k))
    samples = pd.concat(parts, ignore_index=True)
    require(
        samples.method.value_counts().to_dict() == dict(original=255, strict=329, standard=339, rest=1460),
        "Window counts",
    )
    return samples


def signals(f):
    data = manifests(f)
    inv = pd.read_csv(TABLES / "recordings.csv").query("source=='raw'").set_index(["subject", "dataset"])
    overlap = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("source=='raw'")
    expected = json.loads((CDAN / "run.json").read_text())["raw_sha256"]
    require(len(expected) == 292, "Incomplete file list")
    for file, h in expected.items():
        require(checksum(ROOT / "data" / file) == h, file)
    rows = []
    for (sid, ds), g in data.groupby(["subject", "dataset"]):
        rec = inv.loc[sid, ds]
        path, x, names = read_signal(rec)
        require(
            names == CHANNELS and rec.path in expected and rec.diagnosis == f.loc[sid, "diagnosis"], sid
        )
        ov = overlap.loc[sid]
        suspect = flags[(flags.subject == sid) & (flags.dataset == ds)]
        if ds == PHOTO:
            shared, _, bad, legacy = prepare_signal(x, overlap_for(ov), suspect, True)
            events, blocks = intervals(path, x.shape[1], sid)
            clinical = event_mask(events, len(bad), NOTES, FS // 2)
        else:
            bad = np.zeros(x.shape[1], bool)
            for q in suspect.itertuples():
                bad[q.start_sample : q.end_sample] = True
            shared = np.zeros_like(bad)
            shared[round(ov.closed_start_seconds * FS) : round(ov.closed_end_seconds * FS)] = True
        for r in g.itertuples():
            a, b = r.support_start, r.support_end
            hz = int(r.nominal_hz)
            raw = x[:, a:b]
            require(
                raw.shape == (19, 1000) and not bad[a:b].any() and not shared[a:b].any(),
                sid + " invalid support",
            )
            if ds == PHOTO:
                require(
                    any(
                        z["start_sample"] <= a
                        and b <= z["end_sample"]
                        and z["hz"] == hz
                        and z["eye_state"] == "open eyes"
                        and (r.method == "original" or z["explicit"])
                        for z in blocks
                    ),
                    sid + " timing",
                )
            if r.method == "original":
                y = legacy[:, a:b]
                require(np.isfinite(y).all(), sid + " invalid historical window")
            else:
                require(
                    r.start_sample == a + 100
                    and r.end_sample == b - 100
                    and (ds == REST or not clinical[a:b].any()),
                    sid + " margin",
                )
                y = clean_window(raw)
                require(
                    tests(y)[0] and (r.method == "standard" or np.ptp(raw, axis=1).max() <= 500),
                    sid + " QC",
                )
            rows.append(
                dict(
                    subject=sid,
                    method=r.method,
                    hz=hz,
                    start=r.start_sample,
                    raw_range=np.ptp(raw, axis=1).max(),
                    jump=np.abs(np.diff(raw, axis=1)).max(),
                    **features(y, hz),
                )
            )
    df = pd.DataFrame(rows)
    require(
        np.isfinite(df.drop(columns=["subject", "method", "driving", "lateral_rms"])).all().all()
        and np.isfinite(df.loc[df.method != "rest", ["driving", "lateral_rms"]]).all().all(),
        "Nonfinite",
    )
    df.to_csv(OUT / "window_features.csv", index=False)
    return df


def probability_bounds(frame, models):
    # An alternative ahead of the true class in every component stays ahead under any convex average.
    bounds = []
    for label, names in [("pair", ["original", "strict"]), ("five", NAMES)]:
        gaps = []
        for name in names:
            p = models[name][PRIMARY]
            truth = p.where(pd.get_dummies(frame.diagnosis)[C]).sum(axis=1)
            gaps.append(p.sub(truth, axis=0))
        minimum = pd.DataFrame(np.minimum.reduce(gaps), columns=C, index=frame.index)
        gap = minimum.max(axis=1)
        blocked = gap.gt(1e-6)
        frame[label + "_dominant_alternative"] = minimum.idxmax(axis=1).where(blocked)
        frame[label + "_minimum_lead"] = gap.where(blocked)
        counts = blocked.groupby(frame.diagnosis).sum()
        bounds.append(
            dict(
                components=label,
                blocked=int(blocked.sum()),
                **counts.to_dict(),
                optimistic_BA=(~blocked).groupby(frame.diagnosis).mean().mean(),
            )
        )
    pd.DataFrame(bounds).to_csv(OUT / "averaging_bounds.csv", index=False)


def model_checks(f):
    require(
        json.loads((CDAN / "run.json").read_text())["raw_sha256"]
        == json.loads((NEW / "run.json").read_text())["raw_sha256"],
        "EEG mismatch",
    )
    for name in ["split_audit.csv", "matched_windows.csv"]:
        require(digest(CDAN / name) == digest(NEW / name), name)
    models = {"original": emg.load(OLD, f)}
    per_rate = []
    for prefix, path, epochs in [("", NEW, 25), ("cdan_", CDAN, 35)]:
        for arm in MANIFESTS:
            name = prefix + arm
            models[name] = emg.load(path / arm, f, epochs)
            emg.check_rates(arm, f, models[name], path)
            w = pd.read_csv(path / arm / "photic_windows.csv")
            for sid, g in w.groupby("subject"):
                rates = g.groupby("nominal_hz")[C].mean()
                all_pred = rates.mean().idxmax()
                for hz, v in rates.iterrows():
                    remaining = rates.drop(hz)
                    per_rate.append(
                        dict(
                            subject=sid,
                            method=name,
                            hz=hz,
                            prediction=v.idxmax(),
                            confidence=v.max(),
                            full=all_pred,
                            omitted=remaining.mean().idxmax() if len(remaining) else None,
                        )
                    )
    rate = pd.DataFrame(per_rate)
    rate.to_csv(OUT / "rate_omissions.csv", index=False)
    models[FUSION] = {k: emg.fuse(models["original"][k], models["strict"][k]) for k in emg.CONDITIONS}
    models["original_standard"] = {
        k: emg.fuse(models["original"][k], models["standard"][k]) for k in emg.CONDITIONS
    }
    scores = []
    frame = f.copy()
    for name, frames in models.items():
        for cond, probs in frames.items():
            scores.append(dict(model=name, condition=cond, **emg.score(probs, f.diagnosis)))
            frame[name + "_" + cond] = probs.idxmax(axis=1)
        frame[name + "_confidence"] = frames[PRIMARY].max(axis=1)
    pd.DataFrame(scores).to_csv(OUT / "metrics.csv", index=False)
    for cond, short in [(PRIMARY, "photic"), ("eyes_closed", "rest"), ("eyes_closed_matched", "matched")]:
        hits = frame[[m + "_" + cond for m in NAMES]].eq(f.diagnosis, axis=0)
        frame[short + "_correct_models"] = hits.sum(axis=1)
        frame["fusion_" + short] = frame[FUSION + "_" + cond].eq(f.diagnosis)
    frame["group"] = np.select(
        [frame.photic_correct_models.eq(0), frame.fusion_photic],
        ["persistent", "correct"],
        default="other_error",
    )
    require(
        frame.group.value_counts().to_dict() == dict(persistent=14, correct=52, other_error=7)
        and not frame.loc[frame.group.eq("persistent"), "fusion_photic"].any(),
        "Changed error definition",
    )
    probability_bounds(frame, models)
    frame["same_photic_label"] = frame[[m + "_" + PRIMARY for m in NAMES]].nunique(axis=1).eq(1)
    loso = pd.read_csv(LOSO)
    for cond, short in [(PRIMARY, "photic"), ("eyes_closed", "rest")]:
        g = (
            loso[(loso.arm == "spectral_emg_robust") & (loso.condition == cond)]
            .set_index("subject")
            .sort_index()
        )
        require(
            g.diagnosis.equals(f.diagnosis) and g.prediction.equals(g[C].idxmax(axis=1)), "LOSO pairing"
        )
        frame["loso_" + short] = g.prediction.eq(f.diagnosis)
        frame["loso_" + short + "_prediction"] = g.prediction
    changes = []
    for cond in emg.CONDITIONS:
        for base in ["original", "strict", "original_standard"]:
            a = frame[FUSION + "_" + cond].eq(f.diagnosis)
            b = frame[base + "_" + cond].eq(f.diagnosis)
            changes.append(dict(condition=cond, baseline=base, **emg.delta(a, b, f.diagnosis)))
    pd.DataFrame(changes).to_csv(OUT / "fusion_contrasts.csv", index=False)
    r = rate[rate.method == "strict"].copy()
    r["correct"] = r.prediction.eq(r.subject.map(f.diagnosis))
    frame["strict_rate_hits"] = r.groupby("subject").correct.sum()
    remaining = r.dropna(subset=["omitted"]).copy()
    remaining["flip"] = remaining.omitted.ne(remaining.full)
    remaining["corrected"] = remaining.omitted.eq(remaining.subject.map(f.diagnosis)) & remaining.flip
    frame["strict_any_flip"] = remaining.groupby("subject").flip.any()
    frame["strict_any_corrected"] = remaining.groupby("subject").corrected.any()
    return frame


def metadata(f):
    hashes = pd.read_csv(TABLES / "input_integrity.csv").set_index("path").sha256_after
    demo = []
    inv = pd.read_csv(TABLES / "recordings.csv").query("source=='raw'")
    labels = {"A": "AD", "C": "HC", "F": "FTD"}
    details = pd.DataFrame(index=f.index)
    for ds, name in [(PHOTO, "photo"), (REST, "rest")]:
        key = ds + "/participants.tsv"
        p = ROOT / "data" / key
        require(checksum(p) == hashes.loc[key], key)
        meta = pd.read_csv(p, sep="\t").set_index("participant_id")
        require(meta.index.is_unique, "Duplicate subject")
        meta = meta.loc[f.index]
        demo.append(meta)
        records = inv[inv.dataset == ds].set_index("subject").loc[f.index]
        require(
            meta.Group.map(labels).equals(f.diagnosis)
            and records.internal_group.eq(meta.Group).all()
            and records.participant_group.eq(meta.Group).all()
            and records.channels_match.all()
            and records.internal_subject.is_unique
            and records.signal_sha256.is_unique,
            "Metadata mismatch",
        )
        details[name + "_duration"] = records.duration_seconds
        details[name + "_internal_id"] = records.internal_subject
        if ds == PHOTO:
            details["stale_pointer"] = ~records.filename_matches.astype(bool)
            details["raw_50_ratio"] = records.line50_over_lowband
    pd.testing.assert_frame_equal(*demo)
    details = details.join(demo[0][["Age", "MMSE", "Gender"]])
    details["female"] = details.Gender.eq("F").astype(int)
    flags = pd.read_csv(BLIND).set_index("subject").sort_index()
    require(
        flags.diagnosis.equals(f.diagnosis) and flags.test_fold.equals(f.test_fold), "Blinded audit IDs"
    )
    return details.join(
        flags[
            [
                "eligible_open_eye_seconds",
                "accepted_seconds",
                "residual_blink_140uv",
                "muscle_rms_flagged",
                "clipping_or_flatline",
                "raw_step_or_drift_flagged",
                "event_alignment_questionable",
                "weak_ssvep_lt5db",
                "low_coverage_le4s",
                "fp_max_ptp_uv",
                "lat_emg_rms_max_uv",
            ]
        ]
    )


def aggregate(df, windows):
    for label, g in windows.groupby("method"):
        if label != "rest":
            df[label + "_seconds"] = g.groupby("subject").size() * (2 if label == "original" else 1.6)
            df[label + "_rates"] = g.groupby("subject").hz.nunique()
            df[label + "_both"] = (
                g[g.hz.isin([10, 15])].groupby("subject").hz.nunique().reindex(df.index, fill_value=0).eq(2)
            )
            df[label + "_hz"] = g.groupby("subject").hz.apply(lambda x: "|".join(map(str, sorted(set(x)))))
        features = g.groupby(["subject", "hz"]).mean(numeric_only=True).groupby("subject").mean()
        df = df.join(features.drop(columns="start").add_prefix(label + "_"))
    require(df.original_seconds.eq(df.accepted_seconds).all(), "Packed exposure changed")
    df["strict_alpha_change"] = df.strict_alpha - df.rest_alpha
    df["strict_slow_change"] = df.strict_slow - df.rest_slow
    return df


METRICS = [
    "Age",
    "female",
    "MMSE",
    "photo_duration",
    "rest_duration",
    "eligible_open_eye_seconds",
    "original_seconds",
    "strict_seconds",
    "strict_rates",
    "strict_both",
    "standard_seconds",
    "residual_blink_140uv",
    "muscle_rms_flagged",
    "fp_max_ptp_uv",
    "lat_emg_rms_max_uv",
    "strict_frontal",
    "strict_lateral_rms",
    "strict_raw_range",
    "strict_jump",
    "strict_driving",
    "original_driving",
    "original_line",
    "strict_alpha",
    "strict_slow",
    "strict_corr",
    "strict_corr_plain",
    "rest_alpha",
    "rest_slow",
    "rest_corr",
    "rest_corr_plain",
    "strict_alpha_change",
    "strict_slow_change",
]


def compare(df):
    # Post-hoc participant-level rank screen. Center ranks within diagnosis before permutation.
    records = []
    for (dx, group), g in df.groupby(["diagnosis", "group"]):
        for k in METRICS + [
            "original_confidence",
            "strict_confidence",
            "original_strict_confidence",
            "rest_correct_models",
        ]:
            v = g[k].astype(float)
            records.append(
                dict(
                    diagnosis=dx,
                    group=group,
                    measure=k,
                    n=len(v),
                    median=v.median(),
                    q1=v.quantile(0.25),
                    q3=v.quantile(0.75),
                    mean=v.mean(),
                )
            )
    pd.DataFrame(records).to_csv(OUT / "by_diagnosis.csv", index=False)
    rng = np.random.default_rng(42)
    n = 50000
    scores = []
    for keys in [["diagnosis"], ["diagnosis", "test_fold"]]:
        pop = df[df.group.isin(["persistent", "correct"]) & df.diagnosis.ne("HC")]
        simulated = np.zeros((n, len(METRICS)))
        observed = np.zeros(len(METRICS))
        usable = 0
        for _, g in pop.groupby(keys):
            a = g[METRICS].to_numpy(dtype=float)
            require(np.isfinite(a).all(), "Missing feature")
            case = g.group.eq("persistent").to_numpy()
            if not case.any() or case.all():
                continue
            usable += case.sum()
            x = (rankdata(a, axis=0) - (len(g) + 1) / 2) / len(g)
            observed += case @ x
            for start in range(0, n, 2000):
                masks = rng.permuted(np.broadcast_to(case, (2000, len(g))), axis=1)
                simulated[start : start + 2000] += masks @ x
        p = (1 + (abs(simulated) >= abs(observed) - 1e-10).sum(0)) / (n + 1)
        scores.append(
            pd.DataFrame(
                dict(
                    strata="+".join(keys),
                    measure=METRICS,
                    n_cases=usable,
                    rank_shift=observed / usable,
                    p=p,
                    q_BH=false_discovery_control(p),
                )
            )
        )
    pd.concat(scores).to_csv(OUT / "rank_screen.csv", index=False)


def render_cases(frame):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle

    cases = frame[frame.group == "persistent"].sort_values(["diagnosis", "test_fold"])
    fig, ax = plt.subplots(figsize=(12, 7.45))
    fig.subplots_adjust(left=0.035, right=0.965, top=0.86, bottom=0.12)
    ax.set(xlim=(0, 13), ylim=(14.1, -1.85))
    ax.axis("off")
    ink, muted, teal, brick = "#172c42", "#496178", "#046b61", "#923f29"
    fig.text(
        0.035,
        0.943,
        "Fourteen participants missed by all five photic models",
        fontsize=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.898,
        "Each coloured cell shows the predicted class. Green agrees with the recorded diagnosis. Peach indicates an error.",
        fontsize=10.8,
        color=muted,
    )
    cols = [m + "_" + PRIMARY for m in NAMES] + [
        FUSION + "_" + PRIMARY,
        FUSION + "_eyes_closed",
        FUSION + "_eyes_closed_matched",
        "loso_photic_prediction",
    ]
    xs = [2.9, 3.9, 4.9, 6.05, 7.05, 8.25, 9.25, 10.25, 11.5]
    for x, title in [
        (3.9, "Photic · EMG-robust"),
        (6.55, "Photic · CDAN"),
        (9.25, "Original + Strict"),
        (11.5, "LOSO"),
    ]:
        ax.text(x, -1.4, title, ha="center", color=ink, fontsize=10.5, weight="bold")
    for x, title in zip(
        [0.55, 1.75, *xs, 12.6],
        [
            "ID",
            "Label",
            "Original",
            "Strict",
            "Standard",
            "Strict",
            "Standard",
            "Photic",
            "Rest",
            "Matched",
            "Photic",
            "Time (s)",
        ],
    ):
        ax.text(x, -0.43, title, ha="center", color=muted, fontsize=9)
    for i, (sid, row) in enumerate(cases.iterrows()):
        if i and row.diagnosis != cases.iloc[i - 1].diagnosis:
            ax.axhline(i, color="#96a9ba", lw=1)
        for x, value in [(0.55, sid), (1.75, row.diagnosis), (12.6, f"{row.strict_seconds:.1f}")]:
            ax.text(
                x,
                i + 0.5,
                value,
                va="center",
                ha="center",
                color=ink,
                fontsize=10,
                weight="bold" if x == 1.75 else "normal",
            )
        for x, col in zip(xs, cols):
            hit = row[col] == row.diagnosis
            ax.add_patch(
                Rectangle((x - 0.48, i + 0.045), 0.96, 0.91, color="#d5f1e8" if hit else "#fce7de", lw=0)
            )
            ax.text(
                x,
                i + 0.5,
                row[col],
                ha="center",
                va="center",
                fontsize=10,
                color=teal if hit else brick,
                weight="bold" if hit else "normal",
            )
    fig.text(
        0.035,
        0.068,
        "Original uses 2 s windows. Strict and Standard use 1.6 s windows. Time is the total retained Strict photic duration.",
        fontsize=10,
        color=muted,
    )
    fig.text(
        0.035,
        0.036,
        "Photic predictions weight flash rates equally. LOSO uses the original model protocol on the same people. All other columns use five folds.",
        fontsize=10,
        color=muted,
    )
    fig.savefig(OUT / "case_review.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f = emg.verify()
    frame = model_checks(f).join(metadata(f))
    windows = signals(f)
    frame = aggregate(frame, windows)
    compare(frame)
    frame.to_csv(OUT / "participants.csv")
    frame[frame.group == "persistent"].to_csv(OUT / "case_review.csv")
    render_cases(frame)
    fold = []
    for k, g in frame.groupby("test_fold"):
        for name in [*NAMES, FUSION, "original_standard"]:
            a = g[name + "_" + PRIMARY].eq(g.diagnosis)
            fold.append(
                dict(
                    fold=k,
                    model=name,
                    participants=len(g),
                    persistent=g.group.eq("persistent").sum(),
                    correct=a.sum(),
                    balanced_accuracy=a.groupby(g.diagnosis).mean().mean(),
                )
            )
    pd.DataFrame(fold).to_csv(OUT / "folds.csv", index=False)
    files = [
        *MANIFESTS.values(),
        PACKED,
        BLIND,
        LOSO,
        Path(__file__).resolve(),
        Path(emg.__file__).resolve(),
        TABLES / "participant_folds.csv",
        TABLES / "recordings.csv",
        TABLES / "input_integrity.csv",
        TABLES / "overlaps.csv",
        TABLES / "suspect_intervals.csv",
        ROOT / "scripts/audit_photic_recovery.py",
        ROOT / "scripts/eeg_signal.py",
        ROOT / "scripts/audit_photic_coverage.py",
        *[ROOT / "data" / ds / "participants.tsv" for ds in (PHOTO, REST)],
    ]
    for path in [OLD, NEW, CDAN]:
        files += list(path.rglob("*.csv")) + list(path.rglob("run.json"))
    files += list(OUT.glob("*.csv"))
    (OUT / "checksums.json").write_text(
        json.dumps({p.relative_to(ROOT).as_posix(): digest(p) for p in files}, indent=2)
    )
    print(frame.groupby(["group", "diagnosis"]).size())


if __name__ == "__main__":
    main()
