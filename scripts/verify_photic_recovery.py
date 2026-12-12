"""Independent raw-coordinate and sample matching checks on the recovery audit."""

from local_cohort import cohort_rules
from collections import defaultdict
import json

import numpy as np
import pandas as pd

from audit_photic_recovery import (
    FS,
    OUT,
    PAD,
    TABLES,
    PHOTO,
    REST,
    NOTES,
    ROOT,
    check,
    checksum,
    clean_window,
    read_signal,
    tests,
)
from eeg_signal import GUARD

LENGTH = 100
BUCKETS = 2**22
SENSORS = (8, 9)
METHOD = "local_1.6s"


def verify_samples(merged, records):
    diagnostics = []
    for (sid, ds), g in merged.groupby(["subject", "dataset"]):
        path, raw, _ = read_signal(records.loc[sid, ds])
        cells = g.support_start.to_numpy()[:, None] + np.arange(1000)
        samples = raw[:, cells]
        step = np.abs(np.diff(samples, axis=2)).max(axis=(0, 2))
        amplitude = np.abs(samples).max(axis=(0, 2))
        spread = np.ptp(samples, axis=2).max(axis=0)
        check((step <= 500).all() and (amplitude < 6300).all(), sid + " step or clipping")
        check(not (samples == 0).all(axis=0).any(), sid + " all-channel zeros")
        same = np.diff(samples, axis=2) == 0
        acc = np.cumsum(same, axis=2, dtype=np.int16)
        check(
            not ((acc[:, :, 48] == 49).any() or ((acc[:, :, 49:] - acc[:, :, :-49]) == 49).any()),
            sid + " flat",
        )
        diagnostics.extend(zip([sid] * len(g), [ds] * len(g), g.support_start, amplitude, step, spread))
        if ds == PHOTO:
            ev = pd.read_csv(
                path.with_name(path.name.replace("_eeg.set", "_events.tsv")),
                sep="\t",
                keep_default_na=False,
            )
            tags = ev.trial_type.str.strip().str.lower()
            pos = ev.onset.to_numpy() * FS
            for r in g.itertuples():
                nearby = (pos >= r.support_start - 250) & (pos < r.support_end + 250)
                check(
                    set(tags[nearby]) <= {"open eyes", "closed eyes", "photo/hv mark"},
                    sid + " unreviewed tag",
                )
    raw_checks = pd.DataFrame(
        diagnostics, columns=["subject", "dataset", "support_start", "abs_uv", "jump_uv", "ptp_uv"]
    )
    raw_checks.to_csv(OUT / "raw_checks.csv", index=False)
    return raw_checks


def paired_support(photo, rest, records, overlaps, folds):
    target = photo[photo.method.eq(METHOD) & photo.subject.isin(folds.index)].copy()
    cols = ["subject", "start_sample", "end_sample", "support_start", "support_end", "nominal_hz"]
    target = target[cols].astype({k: int for k in cols[1:]})
    target["dataset"] = PHOTO
    rows = []
    removed = 0
    failed = 0
    for sid, part in rest[rest.subject.isin(folds.index)].groupby("subject"):
        _, x, _ = read_signal(records.loc[sid, REST])
        ov = overlaps.loc[sid]
        lo, hi = [round(ov["closed_" + edge + "_seconds"] * FS) for edge in ("start", "end")]
        for r in part.itertuples():
            a, b = r.start_sample, r.end_sample
            if a - GUARD < hi and b + GUARD > lo:
                removed += 1
                continue
            raw = x[:, a:b]
            if np.abs(raw).max() >= 6300 or not tests(clean_window(raw))[0]:
                failed += 1
                continue
            rows.append((sid, a + PAD, b - PAD, a, b, 0, REST))
    merged = pd.concat([target, pd.DataFrame(rows, columns=cols + ["dataset"])], ignore_index=True)
    merged["test_fold"] = merged.subject.map(folds)
    check((merged.end_sample - merged.start_sample == 800).all(), "Incorrect output length")
    check((merged.support_end - merged.support_start == 1000).all(), "Incorrect raw length")
    check(
        not merged.test_fold.isna().any() and merged.groupby("subject").test_fold.nunique().eq(1).all(),
        "Fold mapping",
    )
    check(
        all(set(g.subject) == set(folds.index) for _, g in merged.groupby("dataset")), "Lost participants"
    )
    for (sid, ds), g in merged.groupby(["subject", "dataset"]):
        g = g.sort_values("support_start")
        check(
            np.all(g.support_start.to_numpy()[1:] >= g.support_end.to_numpy()[:-1]), sid + " reused context"
        )
        ov = overlaps.loc[sid]
        if ds == REST or ov.classification != "candidate_only":
            prefix = "closed" if ds == REST else "photo"
            lo, hi = [round(ov[prefix + "_" + edge + "_seconds"] * FS) for edge in ("start", "end")]
            check(not ((g.support_start < hi) & (g.support_end > lo)).any(), sid + " possible overlap")
    return merged, dict(
        rest_kept=len(rows),
        rest_excluded_overlap_guard=removed,
        rest_failed_local_qc=failed,
        photic_kept=len(target),
    )


def signatures(x):
    # Four temporal samples form an index. Compare all channels before flagging matches.
    a = np.ascontiguousarray(x, dtype="<f4").view("<u4").astype(np.uint64)
    n = len(a) - LENGTH + 1
    return (
        (
            a[:n] * 73856093
            ^ a[13 : 13 + n] * 19349663
            ^ a[58 : 58 + n] * 83492791
            ^ a[98 : 98 + n] * 2654435761
        )
        % BUCKETS
    ).astype(np.int32)


def build_index(photos, records):
    lookup = [defaultdict(list) for _ in SENSORS]
    matches = []
    for sid, part in photos.groupby("subject"):
        rec = records.loc[sid, PHOTO]
        path, x, _ = read_signal(rec)
        ev = pd.read_csv(
            path.with_name(path.name.replace("_eeg.set", "_events.tsv")), sep="\t", keep_default_na=False
        )
        labels = ev.trial_type.str.strip().str.lower()
        pos = np.ceil(ev.onset.to_numpy() * FS - 1e-8).astype(int)
        check(np.max(np.abs(ev["sample"].astype(float) - ev.onset * FS)) < 0.01, sid + " event clock")
        eyes = labels.isin(["open eyes", "closed eyes"]).to_numpy()
        nominal = labels.str.fullmatch(r"photo\s+\d+\s*hz").to_numpy()
        pulses = pos[labels == "photo/hv mark"]
        notes = pos[labels.str.contains(NOTES)]
        offsets = set()
        for r in part.itertuples():
            a, b = r.start_sample, r.end_sample
            if r.method != "legacy":
                a, b = int(r.support_start), int(r.support_end)
                state = "closed eyes" if r.method == "closed_stim_only" else "open eyes"
                ix = np.flatnonzero(eyes & (pos <= a))[-1]
                check(
                    labels.iloc[ix] == state
                    and pos[ix] == r.interval_start
                    and not (eyes & (pos > a) & (pos < b)).any(),
                    sid + " eye state",
                )
                photo = np.flatnonzero(nominal & (pos <= a))[-1]
                check(
                    int(labels.iloc[photo].split()[1][:-2]) == r.nominal_hz
                    and not (nominal & (pos > a) & (pos < b)).any(),
                    sid + " train",
                )
                check(not np.any((notes >= a - FS // 2) & (notes < b + FS // 2)), sid + " note")
                left = np.searchsorted(pulses, a, side="right") - 1
                right = np.searchsorted(pulses, b - 1)
                check(
                    left >= 0
                    and right < len(pulses)
                    and np.diff(pulses[left : right + 1]).max() <= 1.5 * FS / r.nominal_hz,
                    sid + " pulse gap",
                )
                check(a + PAD == r.start_sample and b - PAD == r.end_sample, sid + " filter support")
                check(tests(clean_window(x[:, a:b]))[int(r.method == "car_sensitivity")], sid + " QC")
            offsets.update(range(a, b - LENGTH + 1, LENGTH))
        for s in sorted(offsets):
            chunk = x[:, s : s + LENGTH].copy()
            for i, c in enumerate(SENSORS):
                key = int(signatures(chunk[c])[0])
                lookup[i][key].append((sid, s, chunk))
    return lookup


def check_duplicates(records, lookup):
    hit = []
    positive = 0
    found = set()
    masks = []
    for table in lookup:
        mask = np.zeros(BUCKETS, bool)
        mask[list(table)] = True
        masks.append(mask)
    for (sid, source), r in records.iterrows():
        _, x, _ = read_signal(r)
        for c, mask, table in zip(SENSORS, masks, lookup):
            sig = signatures(x[c])
            for start in np.flatnonzero(mask[sig]):
                for subject, s, chunk in table[sig[start]]:
                    if source == PHOTO and sid == subject and start == s:
                        found.add((subject, s))
                        continue
                    equal = int((chunk == x[:, start : start + LENGTH]).all(1).sum())
                    if equal >= 18:
                        hit.append((subject, s, source, sid, int(start), equal))
        positive += 1
        if positive % 44 == 0:
            print("Screened", positive, "recordings", flush=True)
    expected = sum(map(len, lookup[0].values()))
    check(len(found) == expected, "Positive control failed")
    pd.DataFrame(
        sorted(set(hit)),
        columns=["anchor_subject", "anchor_sample", "dataset", "subject", "start", "channels"],
    ).to_csv(OUT / "anchor_matches.csv", index=False)
    return expected, len(set(hit))


def main():
    for filename, expected in json.loads((OUT / "inputs.json").read_text()).items():
        check(checksum(ROOT / filename) == expected, filename + " changed since placement")
    photo = pd.read_csv(OUT / "placements.csv")
    rest = pd.read_csv(OUT / "rest_grid.csv")
    folds = pd.read_csv(TABLES / "participant_folds.csv").set_index("subject").test_fold
    check(
        folds.index.is_unique and len(folds) == 73 and set(folds) == set(range(1, 6)),
        "Invalid frozen folds",
    )
    records = (
        pd.read_csv(TABLES / "recordings.csv").query("source=='raw'").set_index(["subject", "dataset"])
    )
    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    check(set(photo.subject) <= set(rest.subject), "Missing paired rest")
    check(not set(photo.subject) & {cohort_rules()["quarantine"], cohort_rules()["shared_origin"]}, "Quarantine or shared-origin error")
    for (method, sid), part in photo.groupby(["method", "subject"]):
        if method in ("half_stride", "shared_context"):
            continue
        part = part.sort_values("start_sample")
        margin = 0 if method == "legacy" else PAD
        check(
            np.all(part.start_sample.to_numpy()[1:] - part.end_sample.to_numpy()[:-1] >= 2 * margin),
            sid + " reused signal",
        )
    for sid, ov in overlaps.iterrows():
        if ov.classification == "candidate_only":
            continue
        for frame, prefix in [(photo, "photo"), (rest, "closed")]:
            part = frame[frame.subject == sid]
            margin = PAD if prefix == "photo" else 0
            lo, hi = [round(ov[prefix + "_" + k + "_seconds"] * FS) for k in ("start", "end")]
            left = part.start_sample - (
                np.where(part.method == "legacy", 0, margin) if prefix == "photo" else 0
            )
            right = part.end_sample + (
                np.where(part.method == "legacy", 0, margin) if prefix == "photo" else 0
            )
            check(not ((left < hi) & (right > lo)).any(), sid + " shared origin")
    audits = []
    for k in range(1, 6):
        for j in range(1, 6):
            if j == k:
                continue
            test = set(folds[folds == k].index)
            val = set(folds[folds == j].index)
            train = set(folds.index) - test - val
            check(
                not (train & test or train & val or test & val) and len(train | val | test) == 73,
                "Subject leakage",
            )
            for method in sorted(photo.method.unique()):
                target = set(photo[photo.method == method].subject) & set(folds.index)
                source = set(rest.subject) & set(folds.index)
                check(not ((source & train | target & train) & (val | test)), "Cross-condition leakage")
                audits.append(
                    (
                        k,
                        j,
                        method,
                        len(source & train),
                        len(target & train),
                        len(target & val),
                        len(target & test),
                    )
                )
    pd.DataFrame(
        audits, columns=["outer", "inner", "method", "source_train", "adapt", "validation", "test"]
    ).to_csv(OUT / "fold_checks.csv", index=False)
    lookup = build_index(photo, records)
    n, hits = check_duplicates(records, lookup)
    check(hits == 0, "Inspect anchor_matches.csv before use")
    pairs, counts = paired_support(photo, rest, records, overlaps, folds)
    strict = photo[photo.method.eq("strict_1.6s") & photo.subject.isin(folds.index)].copy()
    strict["dataset"] = PHOTO
    strict["test_fold"] = strict.subject.map(folds)
    strict = strict[pairs.columns].astype(pairs.dtypes.to_dict())
    keys = ["subject", "dataset", "support_start"]
    raw_checks = verify_samples(pd.concat([pairs, strict]).drop_duplicates(keys), records)
    passed = raw_checks[raw_checks.ptp_uv <= 500][keys]
    stringent = pd.concat([pairs[pairs.dataset == REST], strict]).merge(passed, on=keys, validate="1:1")
    check(len(stringent[stringent.dataset == PHOTO]) == len(strict), "Strict prefilter range")
    for ds in (REST, PHOTO):
        by_subject = stringent[stringent.dataset == ds].set_index("subject").test_fold
        check(
            set(by_subject.index) == set(folds.index) and (by_subject == folds.loc[by_subject.index]).all(),
            "Strict fold membership",
        )
    counts["strict_rest"] = len(stringent) - len(strict)
    counts["strict_photic"] = len(strict)
    for k in range(1, 6):
        for j in set(range(1, 6)) - {k}:
            development = pairs[~pairs.test_fold.isin([k, j])]
            source = set(development[development.dataset == REST].subject)
            adaptation = set(development[development.dataset == PHOTO].subject)
            validation = set(pairs[pairs.test_fold == j].subject)
            test = set(pairs[pairs.test_fold == k].subject)
            check(
                source == adaptation
                and source.isdisjoint(validation | test)
                and validation.isdisjoint(test)
                and source | validation | test == set(folds.index),
                "Fold leakage",
            )
    pairs.sort_values(["subject", "dataset", "start_sample"]).to_csv(
        OUT / "paired_1.6s_review.csv", index=False
    )
    stringent.sort_values(["subject", "dataset", "start_sample"]).to_csv(
        OUT / "paired_1.6s_strict_review.csv", index=False
    )
    report = dict(
        anchors=n,
        unexpected_matches=hits,
        outer=5,
        inner_splits=20,
        participants=73,
        recordings=len(records),
        confirmed_pairs=int((overlaps.classification != "candidate_only").sum()),
        **counts,
        verified_sha256={
            name: checksum(OUT / name)
            for name in (
                "placements.csv",
                "intervals.csv",
                "rest_grid.csv",
                "paired_1.6s_review.csv",
                "paired_1.6s_strict_review.csv",
                "raw_checks.csv",
                "inputs.json",
            )
        }
    )
    print(report)
    (OUT / "checks.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
