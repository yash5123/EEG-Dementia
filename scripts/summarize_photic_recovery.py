"""Descriptive comparisons only, after placement and raw-sample checks have passed."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_photic_recovery import (
    OUT,
    TABLES,
    PHOTO,
    RATES,
    ROOT,
    FS,
    overlap_for,
    check,
    checksum,
    read_signal,
    clean_window,
    measure,
)
from eeg_signal import prepare_signal
from verify_photic_recovery import METHOD


def union(frame):
    total = 0
    for _, group in frame.groupby("subject"):
        last = 0
        for r in group.sort_values("start_sample").itertuples():
            total += max(0, r.end_sample - max(last, r.start_sample))
            last = max(last, r.end_sample)
    return total / FS


def contrasts(frame):
    p = frame.groupby(["subject", "nominal_hz"])[["snr10", "snr15"]].mean().unstack()
    return pd.DataFrame({"db10": p.snr10[10] - p.snr10[15], "db15": p.snr15[15] - p.snr15[10]}).dropna()


def summarize(photo, demo, folds):
    summary, by_rate, groups, responses = [], [], [], []
    for cohort, frame in [("fixed", photo[photo.subject.isin(folds.index)]), ("all", photo)]:
        old = frame[frame.method == "legacy"]
        for name, part in frame.groupby("method"):
            counts = part.groupby("subject").size()
            stats = dict(cohort=cohort, method=name)
            time = union(part)
            combined = union(pd.concat([part, old]))
            response = contrasts(part)
            if cohort == "fixed":
                responses.append(response.assign(method=name).reset_index())
            quality = (
                part.groupby("subject")[["fp_ptp", "emg_ratio", "power_line", "delta"]].median().median()
            )
            summary.append(
                dict(
                    **stats,
                    people=len(counts),
                    windows=len(part),
                    unique_seconds=time,
                    gained_s=combined - union(old),
                    lost_s=combined - time,
                    singletons=int((counts == 1).sum()),
                    min_windows=counts.min(),
                    median_windows=counts.median(),
                    both=len(response),
                    **response.median().to_dict(),
                    **quality.to_dict(),
                )
            )
            for rate, sub in part.groupby("nominal_hz"):
                by_rate.append(
                    dict(
                        **stats,
                        hz=rate,
                        people=sub.subject.nunique(),
                        n=len(sub),
                        seconds=union(sub),
                        median_snr=sub.groupby("subject").snr.mean().median(),
                    )
                )
            for dx, ids in demo.groupby("diagnosis").groups.items():
                v = counts[counts.index.isin(ids)]
                groups.append(
                    dict(**stats, diagnosis=dx, people=len(v), windows=v.sum(), median_windows=v.median())
                )
    result = pd.DataFrame(summary)
    result.to_csv(OUT / "summary.csv", index=False, float_format="%.9g")
    rates = pd.DataFrame(by_rate)
    rates.to_csv(OUT / "rates.csv", index=False)
    pd.DataFrame(groups).to_csv(OUT / "groups.csv", index=False)
    responses = pd.concat(responses, ignore_index=True)
    responses.to_csv(OUT / "selectivity.csv", index=False)
    matched = responses[responses.method == "legacy"].merge(
        responses[responses.method == METHOD], on="subject", suffixes=("_prior", "_local"), validate="1:1"
    )
    matched.to_csv(OUT / "matched_selectivity.csv", index=False)
    prior = responses[responses.method == "legacy"].set_index("subject")
    comparisons = []
    for name, group in responses.groupby("method"):
        paired = group.set_index("subject").join(prior.add_suffix("_prior"), how="inner")
        comparisons.append(
            dict(method=name, people=len(paired), **paired.median(numeric_only=True).to_dict())
        )
    pd.DataFrame(comparisons).to_csv(OUT / "matched_methods.csv", index=False)
    return result[result.cohort == "fixed"].set_index("method"), rates[rates.cohort == "fixed"], matched


def same_samples(placements, demo):
    # Compare identical central 800 samples using either the old or new preprocessing.
    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("source=='raw' and dataset==@PHOTO")
    rows = []
    for sid, part in placements.groupby("subject"):
        _, raw, _ = read_signal(demo.loc[sid])
        _, _, _, old = prepare_signal(
            raw, overlap_for(overlaps.loc[sid]), flags[flags.subject == sid], True
        )
        for r in part.itertuples():
            a, b = int(r.support_start), int(r.support_end)
            x = old[:, r.start_sample : r.end_sample].astype(float)
            if not np.isfinite(x).all():
                continue
            y = clean_window(raw[:, a:b])
            for key, value in measure(y, r.nominal_hz).items():
                check(np.isclose(value, getattr(r, key), rtol=1e-6, atol=1e-12), "Local measure changed")
            x -= x.mean(0)
            y -= y.mean(0)
            rows.append(
                dict(
                    subject=sid,
                    start=r.start_sample,
                    hz=r.nominal_hz,
                    waveform_r=np.corrcoef(x.ravel(), y.ravel())[0, 1],
                    **{"prior_" + k: v for k, v in measure(x, r.nominal_hz).items()},
                    **{"local_" + k: v for k, v in measure(y, r.nominal_hz).items()},
                )
            )
    stats = pd.DataFrame(rows)
    stats.to_csv(OUT / "same_samples.csv", index=False)
    stats.drop(columns=["start", "hz"]).groupby("subject").median().median().rename("median").to_csv(
        OUT / "filter_comparison.csv"
    )


def chart(rates, matched):
    names = [
        "legacy",
        "local_2s",
        METHOD,
        "strict_1.6s",
        "buffered_1.6s",
        "local_1.5s",
        "local_1.2s",
        "local_1s",
    ]
    labels = [
        "Original 2 s",
        "Local 2 s",
        "Local 1.6 s",
        "Strict 1.6 s",
        "Buffered 1.6 s",
        "Local 1.5 s",
        "Local 1.2 s",
        "Local 1 s",
    ]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.1), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.21, top=0.77, wspace=0.31)
    fig.suptitle(
        "Open-eye stimulation  |  73 original participants", x=0.02, ha="left", fontsize=17, weight="bold"
    )
    base = np.zeros(len(names))
    for rate, color in zip(RATES, ["#89c3c4", "#12646c", "#34486c", "#db9754"]):
        v = rates[rates.hz == rate].set_index("method").loc[names, "seconds"].to_numpy()
        ax.barh(labels, v, left=base, label=f"{rate} Hz", color=color, height=0.65)
        base += v
    ax.invert_yaxis()
    for i, n in enumerate(names):
        ax.text(base[i] + 6, i, f"{base[i]:.1f} s", va="center", fontsize=9)
    ax.set_xlim(0, 750)
    ax.set_title("Distinct output time by flash rate", loc="left", pad=14)
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(-0.03, -0.09), frameon=False, fontsize=9)
    for i, rate in enumerate([10, 15]):
        x = matched[f"db{rate}_prior"]
        y = matched[f"db{rate}_local"]
        bx.plot([i * 3, i * 3 + 1], np.array([x, y]), color="#7892a8", alpha=0.26, lw=0.9)
        bx.plot([i * 3, i * 3 + 1], [x.median(), y.median()], color="#12646c", marker="o", lw=3)
    bx.axhline(0, color="#bd6331", ls="--", lw=0.8)
    bx.set_xticks([0, 1, 3, 4], ["Prior", "Local 1.6 s", "Prior", "Local 1.6 s"])
    bx.set_xlabel("10 Hz                         15 Hz")
    bx.set_ylabel("Matched minus other flash rate (dB)")
    bx.set_title(f"Occipital selectivity  |  {len(matched)} paired people", loc="left", pad=14)
    for a in (ax, bx):
        a.spines[["top", "right", "left"]].set_visible(False)
        a.tick_params(axis="both", length=0, pad=6)
    fig.text(
        0.02,
        0.02,
        "Local 2 s retained 72 people. Other bars include all 73. Each thin line represents one participant and the thick line shows medians.",
        fontsize=9,
    )
    fig.savefig(OUT / "recovery.png", dpi=160)
    plt.close(fig)


def main():
    report = json.loads((OUT / "checks.json").read_text())
    check(report["unexpected_matches"] == 0, "Resolve possible duplicates")
    for name, value in report["verified_sha256"].items():
        check(checksum(OUT / name) == value, "Changed after verification: " + name)
    photo = pd.read_csv(OUT / "placements.csv")
    demo = (
        pd.read_csv(TABLES / "recordings.csv")
        .query("dataset==@PHOTO and source=='raw'")
        .set_index("subject")
    )
    folds = pd.read_csv(TABLES / "participant_folds.csv").set_index("subject")
    check(folds.diagnosis.equals(demo.loc[folds.index, "diagnosis"]), "Diagnosis mismatch")
    selected = photo[photo.method == METHOD]
    fixed = selected[selected.subject.isin(folds.index)]
    check(len(fixed) == report["photic_kept"], "Re-run verification")
    summary, rates, matched = summarize(photo, demo, folds)
    same_samples(fixed, demo)
    fixed.groupby(["nominal_hz", "baseline_guarded"])[["snr", "fp_ptp", "emg_ratio"]].agg(
        ["size", "median"]
    ).to_csv(OUT / "guard_sensitivity.csv")
    blocks = pd.read_csv(OUT / "intervals.csv")
    people = demo[["diagnosis"]].join(folds.test_fold)
    for name, part in photo.groupby("method"):
        people[name] = part.groupby("subject").size().reindex(people.index, fill_value=0)
    opened = blocks[blocks.explicit & (blocks.eye_state == "open eyes") & blocks.hz.isin(RATES)]
    for field in ["seconds", "shared_seconds", "artifact_seconds", "clinical_seconds"]:
        people[field] = opened.groupby("subject")[field].sum().reindex(people.index, fill_value=0)
    people.to_csv(OUT / "coverage_by_person.csv")
    people[people.test_fold.isna()].to_csv(OUT / "expansion_review.csv")
    chart(rates, matched)
    tracked = [
        ROOT / "scripts" / name
        for name in (
            "audit_photic_recovery.py",
            "verify_photic_recovery.py",
            "summarize_photic_recovery.py",
            "audit_photic_coverage.py",
            "eeg_signal.py",
            "train_bandpower_baseline.py",
        )
    ]
    (OUT / "checksums.json").write_text(
        json.dumps(
            {
                p.relative_to(ROOT).as_posix(): checksum(p)
                for p in [*tracked, *sorted(OUT.glob("*.csv")), OUT / "checks.json", OUT / "inputs.json"]
            },
            indent=2,
        )
    )
    print(summary.iloc[:, :11].round(3).to_string())
    print(len(matched), matched.median(numeric_only=True).round(3).to_dict())


if __name__ == "__main__":
    main()
