"""Fixed 2 s resting connectivity with 14 additional training participants and 73 evaluation participants."""

from local_cohort import cohort_rules
import json
import tempfile
from hashlib import sha256
from pathlib import Path

import train_resting_connectivity as rc
import numpy as np
import pandas as pd

from analyze_emg_complementarity import delta, digest, require
from eeg_signal import FS, GUARD, prepare_signal, read_signal
from train_bandpower_baseline import ROOT, REST, TABLES, OUTPUTS, verify_raw

OUT = OUTPUTS / "resting_connectivity_extra87"
BASE = ROOT / "results/resting_connectivity/20261214T112418769251Z_full"
REFERENCE = BASE / "participant_predictions.csv"
REFERENCE_HASH = "3b0cef7970b41839740a27e1a8175280679b051b9f648cff53dc349400895d18"
SUPPORT_HASH = "ee57e9ea9662d8aef0644d1ab6269ec04e032b2f10aaafe07fdf955a32a16e06"
EXTRA = frozenset(cohort_rules()["extra_training"])
ARM = "2s_extra87"
N = 2 * FS


def expanded_partition(rows, people, outer, inner):
    paired, evaluate = rc.partition(rows, people, outer, inner)
    extra = rows.subject.isin(EXTRA)
    train = rows[extra | rows.index.isin(paired.index)]
    held = set(people.loc[people.test_fold == outer, "subject"])
    require(
        not EXTRA.intersection(people.subject)
        and set(rows.loc[extra, "subject"]) == EXTRA
        and rows.test_fold.eq(0).equals(extra)
        and set(train.subject) == set(paired.subject) | EXTRA
        and not set(train.subject).intersection(held | set(evaluate.subject))
        and not EXTRA.intersection(evaluate.subject)
        and train.dataset.eq(REST).all()
        and train.index.is_unique,
        "Training-only or held-out participant in the wrong partition",
    )
    return train, evaluate


def additional_windows(inventory, overlaps):
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("dataset == @REST and source == 'raw'")
    spans = []
    for rec in inventory.sort_values("subject").itertuples():
        sid = rec.subject
        _, raw, names = read_signal(rec)
        require(names == rc.rest.CHANNELS, f"Montage mismatch for {sid}")
        shared, _, bad, y = prepare_signal(raw, overlaps.loc[sid], flags[flags.subject == sid], False)
        blocked = shared | bad
        x = y[:, : y.shape[1] // N * N].reshape(19, -1, N)
        before = np.ptp(x, axis=2)
        after = np.ptp(x - x.mean(axis=0), axis=2)
        valid = ((before >= 0.5) & (before <= 200) & (after >= 0.5) & (after <= 200)).all(axis=0)
        for start in np.flatnonzero(valid) * N:
            require(
                start >= GUARD
                and start + N + GUARD <= len(blocked)
                and not blocked[start - GUARD : start + N + GUARD].any(),
                f"Unsafe filter support for {sid}",
            )
            spans.append((sid, int(start)))
    require(
        len(spans) == 3411 and sha256(json.dumps(spans).encode()).hexdigest() == SUPPORT_HASH,
        "Additional resting intervals differ from the audited 2 s supports",
    )
    frame = pd.DataFrame(spans, columns=["subject", "start_sample"])
    frame["end_sample"] = frame.start_sample + N
    frame["seconds"] = 2
    frame["dataset"] = REST
    frame["test_fold"] = 0
    frame["diagnosis"] = frame.subject.map(inventory.set_index("subject").diagnosis)
    return frame


def study_data():
    people, windows, overlaps, hashes = rc.rest.manifests()
    paired = rc.layouts(people, windows)["2s"][0]
    blocked = cohort_rules()["quarantine"]
    inventory = pd.read_csv(TABLES / "recordings.csv").query(
        "dataset == @REST and source == 'raw' and subject != @blocked"
    )
    require(
        len(inventory) == inventory.subject.nunique() == 87
        and set(inventory.subject) - set(people.subject) == EXTRA
        and inventory.path.nunique() == inventory.signal_sha256.nunique() == 87
        and inventory.sampling_hz.eq(FS).all()
        and inventory.n_channels.eq(19).all()
        and inventory.group_match.eq(True).all()
        and inventory.channels_match.eq(True).all()
        and inventory.header_dimensions_match.eq(True).all(),
        "Resting inventory mismatch or duplicate recording",
    )
    extra = inventory[inventory.subject.isin(EXTRA)]
    hashes.update(verify_raw(extra))
    require(
        set(hashes) == set(inventory.path) and len(set(hashes.values())) == 87,
        "Resting files missing or duplicated",
    )
    additional = additional_windows(extra, overlaps)
    rows = pd.concat([paired, additional], ignore_index=True)
    require(
        len(rows) == 28024
        and rows.subject.nunique() == 87
        and rows.groupby("subject").size().min() >= rc.DRAWS
        and rows.diagnosis.isin(rc.C).all()
        and rows.end_sample.sub(rows.start_sample).eq(N).all()
        and not rows.start_sample.lt(rows.groupby("subject").end_sample.shift()).any(),
        "Invalid 2 s cohort or overlapping resting windows",
    )
    pd.testing.assert_frame_equal(rows.iloc[: len(paired)], paired, check_dtype=False)
    arms = {ARM: (rows, np.arange(len(rows))[:, None])}
    audit = rc.audit_splits(arms, people, split=expanded_partition)
    require(len(audit) == 25, "Missing inner or outer partition")
    print("Verified 87 participants, 24,613 original and 3,411 additional resting windows.", flush=True)
    print(
        "20 inner splits and 5 outer refits. All 14 additional participants are training-only.", flush=True
    )
    return people, rows, overlaps, hashes, arms, audit


def checked_predictions(frame, expected, counts):
    g = frame.sort_values("subject").reset_index(drop=True)
    pd.testing.assert_frame_equal(g[rc.KEY], expected, check_dtype=False)
    probs = g[rc.C]
    require(
        probs.ge(0).all().all()
        and np.allclose(probs.sum(axis=1), 1, rtol=0, atol=2e-6)
        and probs.idxmax(axis=1).eq(g.prediction).all()
        and g.subject.map(counts).eq(g.windows).all(),
        "Invalid predictions or evaluation coverage",
    )
    return g


def summarize(out, people, arms, folds, smoke):
    expected = people[people.test_fold.isin(folds)].reset_index(drop=True)
    counts = arms[ARM][0].groupby("subject").size()
    histories, selections, predictions = [], [], []
    for k in folds:
        folder = out / ARM / f"fold_{k}"
        info = json.loads((folder / "complete.json").read_text())
        hist = pd.read_csv(folder / "validation.csv")
        scores = hist.pivot(index="inner", columns="epoch", values="balanced_accuracy")
        curve = rc.cnn.smooth_scores(scores.to_numpy())
        require(
            k not in scores.index
            and (smoke or set(scores.index) == set(rc.rest.FOLDS) - {k})
            and scores.shape == ((1, 1) if smoke else (4, rc.cnn.MAX_EPOCHS))
            and np.isclose(curve.max(), info["selection_score"])
            and np.isclose(curve[info["epochs"] - 1], curve.max()),
            "Invalid inner selection",
        )
        histories.append(hist.assign(outer=k))
        selections.append(dict(outer=k, epochs=info["epochs"], inner_ba=info["selection_score"]))
        pred = pd.read_csv(folder / "predictions.csv")
        require(pred.test_fold.eq(k).all(), "Wrong held-out participant fold")
        predictions.append(pred)
    pd.concat(histories).to_csv(out / "validation_history.csv", index=False)
    pd.DataFrame(selections).to_csv(out / "selection.csv", index=False)
    current = checked_predictions(pd.concat(predictions), expected, counts)
    current.assign(arm=ARM).to_csv(out / "participant_predictions.csv", index=False)
    if smoke:
        print("Resting-only smoke test passed. No performance estimates.")
        return

    require(digest(REFERENCE) == REFERENCE_HASH, "Changed Phase 1 predictions")
    archived = pd.read_csv(REFERENCE)
    baseline = checked_predictions(archived[archived.arm == "2s"], expected, counts)
    truth = expected.diagnosis
    metrics = []
    hits = {}
    changes = expected.copy()
    for name, frame in (("2s", baseline), (ARM, current)):
        hit = frame.prediction.eq(truth)
        hits[name] = hit
        recall = hit.groupby(truth).mean()
        metrics.append(
            dict(
                arm=name,
                condition="eyes_closed",
                participants=len(expected),
                correct=int(hit.sum()),
                balanced_accuracy=recall.mean(),
                **{"recall_" + c: recall[c] for c in rc.C},
            )
        )
        changes[name] = frame.prediction
    changes["corrected"] = hits[ARM] & ~hits["2s"]
    changes["lost"] = ~hits[ARM] & hits["2s"]
    changes.to_csv(out / "participant_changes.csv", index=False)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(out / "metrics.csv", index=False)
    contrast = delta(hits[ARM], hits["2s"], truth)
    pd.DataFrame([dict(left=ARM, right="2s", **contrast)]).to_csv(out / "comparisons.csv", index=False)
    print(metrics.to_string(index=False))
    print(
        f"Gain {contrast['gain']*100:+.2f} pp, 95% paired interval "
        f"[{contrast['low']*100:+.2f}, {contrast['high']*100:+.2f}] pp, "
        f"{contrast['corrected']} corrected and {contrast['lost']} newly incorrect."
    )


def main():
    args = rc.parse_args(__doc__)
    require(digest(REFERENCE) == REFERENCE_HASH, "Missing or changed Phase 1 comparison")
    people, rows, overlaps, hashes, arms, audit = study_data()
    study = dict(
        primary="Expanded training minus archived 2 s Phase 1 participant balanced accuracy",
        selection="Earliest epoch with maximum smoothed mean inner participant BA, fixed 2 s",
        controls="Archived Phase 1 2s predictions used for reporting only",
        reference=REFERENCE.relative_to(ROOT).as_posix(),
        reference_lf_sha256=REFERENCE_HASH,
        extra_support_sha256=SUPPORT_HASH,
        training_only_subjects=sorted(EXTRA),
        total_participants=87,
        evaluation_participants=len(people),
        excluded=[cohort_rules()["quarantine"]],
        extra_qc="0.5 to 200 uV peak-to-peak on every channel before and after CAR",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        cache = np.memmap(Path(tmp) / "rest.bin", mode="w+", dtype="float32", shape=(len(rows), 19, N))
        try:
            rc.fill_cache(cache, rows, overlaps)
            if args.verify_data:
                print("Verified all resting inputs and filter support.")
                return
            rc.train(
                args,
                people,
                rows,
                arms,
                hashes,
                audit,
                cache,
                root=OUT,
                split=expanded_partition,
                summarize=summarize,
                study=study,
            )
        finally:
            rc.cnn.close_memmap(cache)


if __name__ == "__main__":
    main()
