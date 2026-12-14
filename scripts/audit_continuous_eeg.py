"""Audit label-free pretraining inputs. No model training or fitted transforms."""

from local_cohort import cohort_rules
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

from audit_photic_recovery import (
    CHANNELS,
    FS,
    PAD,
    PACKED,
    PHOTO,
    REST,
    ROOT,
    TABLES,
    TAPS,
    check,
    checksum,
    clean_window,
    event_mask,
    intervals,
    read_signal,
    tests,
    verify_raw,
)
from eeg_signal import GUARD, runs

OUT = ROOT / "supporting_materials/outputs/continuous_eeg_audit"
WIDTH = 2 * FS
SPAN = WIDTH + 2 * PAD
BLOCKED = cohort_rules()["quarantine"]
STAGES = [
    "quarantine",
    "shared",
    "candidate",
    "protocol",
    "artifact",
    "event",
    "fragment",
    "raw_range",
    "filtered_range",
    "fir_context",
    "retained",
]


def inputs():
    rec = pd.read_csv(TABLES / "recordings.csv").query("source=='raw'")
    folds = pd.read_csv(TABLES / "participant_folds.csv").set_index("subject").sort_index()
    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("source=='raw'")
    subjects = set(overlaps.index)
    check(
        len(rec) == 176
        and len(subjects) == len(overlaps) == 88
        and set(zip(rec.subject, rec.dataset)) == {(s, d) for s in subjects for d in [REST, PHOTO]},
        "Incomplete raw inventory",
    )
    check(
        len(folds) == 73
        and folds.index.is_unique
        and set(folds.index) <= subjects - {BLOCKED}
        and set(folds.test_fold) == set(range(1, 6)),
        "Unexpected benchmark",
    )
    check(
        rec.signal_sha256.is_unique
        and rec.channels_match.all()
        and rec.header_dimensions_match.all()
        and rec.external_size_matches.all(),
        "Header or whole-file uniqueness check failed",
    )
    check(
        list(rec.loc[~rec.group_match, ["dataset", "subject"]].itertuples(index=False, name=None))
        == [(PHOTO, BLOCKED)],
        "Review group discrepancies",
    )
    expected = pd.read_csv(TABLES / "input_integrity.csv").set_index("path").sha256_after
    hashes = verify_raw(rec)
    for file in [x.replace("_eeg.set", "_events.tsv") for x in rec[rec.dataset == PHOTO].path] + [
        REST + "/participants.tsv",
        PHOTO + "/participants.tsv",
    ]:
        hashes[file] = checksum(ROOT / "data" / file)
        check(hashes[file] == expected.loc[file], file)
    check(len(hashes) == 354, "Unexpected inventory size")
    meta = [
        pd.read_csv(ROOT / "data" / d / "participants.tsv", sep="\t")
        .set_index("participant_id")
        .sort_index()
        for d in (REST, PHOTO)
    ]
    pd.testing.assert_frame_equal(*meta)
    check(
        meta[0].index.is_unique
        and set(meta[0].index) == subjects
        and rec.subject.map(meta[0].Group).eq(rec.participant_group).all(),
        "Participant mismatch",
    )
    check(
        meta[0].Group.map({"A": "AD", "F": "FTD", "C": "HC"}).loc[folds.index].equals(folds.diagnosis),
        "Benchmark metadata changed",
    )
    old_rest = pd.read_csv(TABLES / "paired_windows.csv").query("dataset==@REST")
    old_photo = pd.read_csv(PACKED)
    old_photo = old_photo[old_photo.subject.isin(folds.index)]
    check((len(old_rest), len(old_photo)) == (24829, 255), "Reference changed")
    old = pd.concat([old_rest, old_photo.assign(dataset=PHOTO)])
    check((old.end_sample - old.start_sample).eq(WIDTH).all(), "Historical window length")
    return rec, folds, overlaps, flags, old, hashes


def artifact_mask(x, flags):
    n = x.shape[1]
    bad = np.zeros(n, bool)
    for f in flags.itertuples():
        check(0 <= f.start_sample < f.end_sample <= n, "Invalid artifact bounds")
        bad[f.start_sample : f.end_sample] = True
    for ch in x:
        for a, b in runs(ch == 0):
            if b - a >= FS // 10:
                bad[a:b] = True
        for a, b in runs(np.diff(ch) == 0):
            if b - a + 1 >= FS // 10:
                bad[a : b + 1] = True
    bad |= (np.abs(x) >= 6300).any(axis=0)
    jumps = (np.abs(np.diff(x, axis=1)) > 500).any(axis=0)
    bad[:-1] |= jumps
    bad[1:] |= jumps
    return maximum_filter1d(bad, size=4 * FS + 1, mode="constant")


def protocol(path, n, sid):
    events, blocks = intervals(path, n, sid)
    check(
        events["index"].between(0, n - 1).all() and events["index"].is_monotonic_increasing, sid + " timing"
    )
    pulse = events.loc[events.label.eq("photo/hv mark"), "index"]
    check(len(pulse) > 0, sid + " missing pulses")
    start, stop = int(pulse.min()), int(pulse.max()) + 1
    switches = events.loc[events.label.str.contains("cal|reset|^pat "), "index"]
    check(
        (switches >= stop).all() or (sid == cohort_rules()["post_reset"] and not switches.between(start, stop - 1).any()),
        sid + " protocol change",
    )
    outside = np.ones(n, bool)
    outside[start:stop] = False
    known = events.label.str.fullmatch(r"photo/hv mark|photo\s+\d+\s*hz|open eyes|closed eyes")
    marks = events.loc[~known].copy()
    # Exclude ambiguous annotations just like explicit clinical notes.
    marked = event_mask(marks, n, ".*", FS // 2)
    edges = {start, stop}
    edges.update(
        int(i) for i in events.loc[known & events.label.ne("photo/hv mark"), "index"] if start < i < stop
    )
    train = np.zeros(n, bool)
    for b in blocks:
        i, j = b["start_sample"], b["end_sample"]
        check(start <= i < j <= stop and not train[i:j].any(), sid + " pulse train")
        train[i:j] = True
        edges.update([i, j])
    for i in pulse:
        if not train[i]:
            marked[max(0, i - FS // 2) : i + FS // 2 + 1] = True
    return outside, marked, sorted(edges), train


def scan(r, ov, flags, old, pool, *, mask_candidates=True):
    sid, ds, n = r.subject, r.dataset, r.n_samples
    path, x, names = read_signal(r)
    check(
        names == CHANNELS and x.shape == (19, n) and r.sampling_hz == FS and np.isfinite(x).all(),
        sid + " montage",
    )
    tally = dict(subject=sid, dataset=ds, pool=pool, raw=n, **dict.fromkeys(STAGES, 0))
    keep = np.ones(n, bool)

    def remove(key, mask):
        tally[key] = int((keep & mask).sum())
        keep[mask] = False

    prefix = "closed" if ds == REST else "photo"
    a, b = [int(round(ov[f"{prefix}_{edge}_seconds"] * FS)) for edge in ("start", "end")]
    check(0 <= a <= b <= n and b - a == round(ov.overlap_seconds * FS), sid + " overlap bounds")
    shared = np.zeros(n, bool)
    if mask_candidates or ov.classification != "candidate_only":
        shared[max(0, a - GUARD) : min(n, b + GUARD)] = True
    if sid == BLOCKED:
        tally["quarantine"] = n
        return tally, []
    remove("candidate" if ov.classification == "candidate_only" else "shared", shared)
    if ds == PHOTO:
        outside, marked, edges, train = protocol(path, n, sid)
        remove("protocol", outside)
    else:
        edges = [0, n]
        marked = np.zeros(n, bool)
    remove("artifact", artifact_mask(x, flags))
    remove("event", marked)
    prior = np.zeros(n, bool)
    for row in old.itertuples():
        i, j = row.start_sample, row.end_sample
        check(0 <= i < j <= n and not prior[i:j].any(), sid + " invalid historical index")
        prior[i:j] = True
    tally["before_packing"] = int(keep.sum())
    places = []
    longest = 0
    used = np.zeros(n, bool)
    for i, j in zip(edges, edges[1:]):
        for left, right in runs(keep[i:j]):
            lo, hi = int(left + i), int(right + i)
            longest = max(longest, hi - lo)
            tally["fragment"] += (hi - lo) % SPAN
            for s in range(lo, hi - SPAN + 1, SPAN):
                t = s + SPAN
                raw = x[:, s:t]
                if np.ptp(raw, axis=1).max() > 500:
                    tally["raw_range"] += SPAN
                    continue
                y = clean_window(raw)
                if not tests(y)[0]:
                    tally["filtered_range"] += SPAN
                    continue
                a, b = s + PAD, t - PAD
                check(
                    y.shape == (19, WIDTH)
                    and np.isfinite(y).all()
                    and keep[s:t].all()
                    and not used[s:t].any()
                    and not shared[s:t].any(),
                    sid + " support violation",
                )
                used[s:t] = True
                part = "rest" if ds == REST else ("pulse_train" if train[s] else "other_in_protocol")
                if ds == PHOTO:
                    check(train[s:t].all() or not train[s:t].any(), sid + " mixed interval")
                places.append(
                    dict(
                        subject=sid,
                        dataset=ds,
                        portion=part,
                        interval_start=lo,
                        support_start=s,
                        support_end=t,
                        start_sample=a,
                        end_sample=b,
                        prior_samples=int(prior[a:b].sum()),
                        prior_support_samples=int(prior[s:t].sum()),
                        fingerprint=sha256(np.ascontiguousarray(raw, dtype="<f4")).hexdigest(),
                    )
                )
    tally.update(
        longest_before_packing=longest, retained=len(places) * WIDTH, fir_context=len(places) * 2 * PAD
    )
    check(sum(tally[k] for k in STAGES) == n and used.sum() == len(places) * SPAN, sid + " time accounting")
    return tally, places


def audit():
    rec, folds, overlaps, flags, old, hashes = inputs()
    print("Verified 176 recordings, 88 event logs and two participant tables.", flush=True)
    records, windows, sensitivity = [], [], []
    for k, r in enumerate(rec.itertuples(), 1):
        sid, ds = r.subject, r.dataset
        pool = "benchmark" if sid in folds.index else ("quarantine" if sid == BLOCKED else "reserve")

        def select(frame):
            return frame[(frame.subject == sid) & (frame.dataset == ds)]

        record, part = scan(r, overlaps.loc[sid], select(flags), select(old), pool)
        if overlaps.loc[sid, "classification"] == "candidate_only":
            _, alternative = scan(
                r, overlaps.loc[sid], select(flags), select(old), pool, mask_candidates=False
            )
            sensitivity.append(
                dict(
                    subject=sid,
                    dataset=ds,
                    pool=pool,
                    masked_seconds=len(part) * WIDTH / FS,
                    unmasked_seconds=len(alternative) * WIDTH / FS,
                )
            )
        records.append(record)
        windows.extend(part)
        if k % 44 == 0:
            print(f"Checked {k}/176 recordings.", flush=True)
    table = pd.DataFrame(records).fillna(0)
    df = pd.DataFrame(windows).sort_values(["subject", "dataset", "support_start"]).reset_index(drop=True)
    check(df.fingerprint.is_unique and BLOCKED not in set(df.subject), "Duplicate support or quarantine")
    for _, g in df.groupby(["subject", "dataset"]):
        check((g.support_start.to_numpy()[1:] >= g.support_end.to_numpy()[:-1]).all(), "Repeated input")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sensitivity).to_csv(OUT / "candidate_sensitivity.csv", index=False)
    table.to_csv(OUT / "recordings_samples.csv", index=False)
    for name, mask in [
        ("benchmark", df.subject.isin(folds.index)),
        ("reserve", ~df.subject.isin(folds.index)),
    ]:
        df.loc[mask].to_csv(OUT / (name + "_windows.csv"), index=False)
    (OUT / "raw_sha256.json").write_text(json.dumps(hashes, indent=2))
    return table, df, folds


def validate_split(subjects, train, val, test, windows):
    check(
        train
        and test
        and train.isdisjoint(val | test)
        and test.isdisjoint(val)
        and train | val | test == subjects,
        "Participant split leakage",
    )
    check(
        set(windows.subject) == train and set(windows.loc[windows.dataset == REST, "subject"]) == train,
        "Unauthorized participant or missing rest data",
    )


def splits(df, folds):
    subjects = set(folds.index)
    check(set(df.subject) == subjects and "diagnosis" not in df.columns, "Invalid benchmark manifest")
    schedules = []
    for k in range(1, 6):
        held = set(folds.index[folds.test_fold == k])
        for j in [0, *sorted(set(range(1, 6)) - {k})]:
            val = set(folds.index[folds.test_fold == j])
            schedules.append(("five_fold", k, j, val, held))
    for k, s in enumerate(sorted(subjects), 1):
        schedules.append(("loso", k, 0, set(), {s}))
    log = []
    rejected = 0
    for scheme, k, j, val, test in schedules:
        train = subjects - val - test
        g = df[df.subject.isin(train)]
        validate_split(subjects, train, val, test, g)
        for unauthorized in [test, val]:
            if not unauthorized:
                continue
            for ds in (REST, PHOTO):
                probe = pd.DataFrame([dict(subject=min(unauthorized), dataset=ds)])
                try:
                    validate_split(
                        subjects, train, val, test, pd.concat([g[["subject", "dataset"]], probe])
                    )
                except ValueError:
                    rejected += 1
                else:
                    raise ValueError("Negative control was accepted")
        log.append(
            dict(
                scheme=scheme,
                outer=k,
                inner=j,
                train="|".join(sorted(train)),
                validation="|".join(sorted(val)),
                test="|".join(sorted(test)),
                train_participants=len(train),
                windows=len(g),
                hours=len(g) * WIDTH / FS / 3600,
                photomark_participants=g.loc[g.dataset == PHOTO, "subject"].nunique(),
                photomark_seconds=g.dataset.eq(PHOTO).sum() * WIDTH / FS,
                outside_prior_hours=(len(g) * WIDTH - g.prior_samples.sum()) / FS / 3600,
            )
        )
    check(len(log) == 98 and rejected == 236, "Incomplete split checks")
    pd.DataFrame(log).to_csv(OUT / "split_audit.csv", index=False)
    return rejected


def describe(table, df, folds):
    base = df[df.subject.isin(folds.index)]
    rejected = splits(base, folds)
    stats = []
    for sid, g in df.groupby("subject"):
        stats.append(
            dict(
                subject=sid,
                pool="benchmark" if sid in folds.index else "reserve",
                windows=len(g),
                seconds=len(g) * WIDTH / FS,
                rest_seconds=g.dataset.eq(REST).sum() * WIDTH / FS,
                photomark_seconds=g.dataset.eq(PHOTO).sum() * WIDTH / FS,
                train_seconds=g.portion.eq("pulse_train").sum() * WIDTH / FS,
                outside_prior_seconds=(
                    (len(g) * WIDTH - g.prior_samples.sum()) / FS if sid in folds.index else None
                ),
            )
        )
    pd.DataFrame(stats).to_csv(OUT / "exposure.csv", index=False)
    losses = table.groupby(["pool", "dataset"])[["raw", *STAGES]].sum() / FS / 3600
    losses.to_csv(OUT / "accounting_hours.csv")
    exposure = []
    for key, g in base.groupby("portion"):
        exposure.append(
            dict(
                portion=key,
                subjects=g.subject.nunique(),
                windows=len(g),
                seconds=len(g) * WIDTH / FS,
                outside_prior_seconds=(len(g) * WIDTH - g.prior_samples.sum()) / FS,
                disjoint_support_windows=int(g.prior_support_samples.eq(0).sum()),
            )
        )
    pd.DataFrame(exposure).to_csv(OUT / "prior_overlap.csv", index=False)
    # Adjacent accepted raw supports can be revisited for longer inputs with fresh filtering and QC.
    lengths = []
    for (sid, ds, portion, _), g in df.groupby(["subject", "dataset", "portion", "interval_start"]):
        starts = g.support_start.to_numpy()
        for run in np.split(starts, np.flatnonzero(np.diff(starts) != SPAN) + 1):
            lengths.append(
                dict(
                    subject=sid,
                    dataset=ds,
                    portion=portion,
                    support_start=int(run[0]),
                    support_end=int(run[-1] + SPAN),
                    supports=len(run),
                    raw_seconds=len(run) * SPAN / FS,
                )
            )
    pd.DataFrame(lengths).to_csv(OUT / "adjacent_supports.csv", index=False)
    files = [Path(__file__).resolve(), PACKED]
    files.extend(
        ROOT / "scripts" / n
        for n in (
            "audit_photic_coverage.py",
            "audit_photic_recovery.py",
            "eeg_signal.py",
            "train_bandpower_baseline.py",
        )
    )
    files.extend(
        TABLES / n
        for n in (
            "input_integrity.csv",
            "recordings.csv",
            "overlaps.csv",
            "suspect_intervals.csv",
            "participant_folds.csv",
            "paired_windows.csv",
        )
    )
    files.extend(sorted(OUT.glob("*.csv")))
    files.append(OUT / "raw_sha256.json")
    audit = dict(
        sampling_hz=FS,
        output_samples=WIDTH,
        raw_support_samples=SPAN,
        fir_sha256=sha256(TAPS.astype("<f8").tobytes()).hexdigest(),
        splits=98,
        negative_checks=rejected,
        windows=len(base),
        paired_hours=len(base) * WIDTH / FS / 3600,
        lf_sha256={
            p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in files
        },
    )
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2))
    print(losses[["raw", "retained"]].round(4))
    print(f"Verified {len(base)} benchmark windows, 98 splits, {rejected} negative controls.")


if __name__ == "__main__":
    describe(*audit())
