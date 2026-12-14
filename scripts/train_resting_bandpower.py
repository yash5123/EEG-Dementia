"""Fixed resting bandpower comparison on the audited two-second intervals."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import train_resting_riemann as rest
import numpy as np
import pandas as pd
import scipy
from scipy.signal import periodogram
from scipy.special import softmax

from analyze_emg_complementarity import delta, digest, require
from eeg_signal import FS, GUARD, prepare_signal, read_signal
from train_bandpower_baseline import BANDS, CLASSES, OUTPUTS, REST, ROOT, TABLES, fit_source

OUT = OUTPUTS / "resting_bandpower"
SUPPORT = ROOT / "results/resting_connectivity/20261214T112418769251Z_full/resting_windows.csv"
PINS = {
    **rest.PINS,
    SUPPORT: "a6f79986af45893fc04be4107bd2db0ad13ce3da3c012a259275e26c956ac6ae",
    ROOT
    / "scripts/train_bandpower_baseline.py": "576fa6cc0197f4d57d529b2e47706c98f61e6ceafdc6556d219208986917bf39",
}
KEY = ["subject", "diagnosis", "test_fold"]
C = CLASSES.tolist()
PAIRS = [
    ("window", "historical"),
    ("window", "median"),
    ("window", "window_fit_median_input"),
    ("window_fit_median_input", "median"),
]


def features(rows, overlaps):
    records = (
        pd.read_csv(TABLES / "recordings.csv")
        .query("dataset==@REST and source=='raw'")
        .set_index("subject")
    )
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("dataset==@REST and source=='raw'")
    x = np.full((len(rows), len(rest.CHANNELS) * len(BANDS)), np.nan)
    for i, (sid, g) in enumerate(rows.groupby("subject"), 1):
        rec = records.loc[sid]
        _, raw, names = read_signal(rec)
        require(
            names == rest.CHANNELS
            and rec.sampling_hz == FS
            and rec.group_match
            and rec.channels_match
            and rec.header_dimensions_match
            and g.diagnosis.eq(rec.diagnosis).all(),
            sid + " metadata",
        )
        shared, _, bad, signal = prepare_signal(raw, overlaps.loc[sid], flags[flags.subject == sid], False)
        forbidden = shared | bad
        for r in g.itertuples():
            a, b = r.start_sample, r.end_sample
            require(
                a >= GUARD
                and b + GUARD <= len(forbidden)
                and b - a == 2 * FS
                and not forbidden[a - GUARD : b + GUARD].any(),
                sid + " unsafe interval",
            )
            y = signal[:, a:b]
            f, density = periodogram(y - y.mean(axis=0), fs=FS, window="hann", axis=1)
            powers = []
            for low, high in BANDS:
                bins = (f >= low) & ((f <= high) if high == 45 else (f < high))
                powers.append(density[:, bins].sum(axis=1) * (f[1] - f[0]))
            x[r.Index] = np.log(np.maximum(np.concatenate(powers), 1e-12))
        if i % 15 == 0 or i == 73:
            print(f"Extracted {i}/73 resting recordings", flush=True)
    require(np.isfinite(x).all(), "Invalid log bandpower")
    return x


def partition(p, rows, k):
    train, test, _ = rest.split(p, k)
    a = rows[rows.test_fold != k]
    b = rows[rows.test_fold == k]
    require(
        set(a.subject) == set(p.subject.iloc[train])
        and set(b.subject) == set(p.subject.iloc[test])
        and not set(a.subject).intersection(b.subject)
        and a.index.intersection(b.index).empty
        and rows.index.is_unique
        and len(a) + len(b) == len(rows),
        "Invalid participant split",
    )
    return a, b


def probabilities(x, state):
    mean, scale, coef = state
    return softmax(((x - mean) / scale) @ coef[:-1] + coef[-1], axis=1)


def evaluate(p, rows, x, out):
    audit, results = [], []
    for k in rest.FOLDS:
        train, test = partition(p, rows, k)
        groups = list(train.groupby("subject"))
        medians = np.stack([np.median(x[g.index], axis=0) for _, g in groups])
        subjects = train.drop_duplicates("subject").sort_values("subject")
        require(subjects.subject.tolist() == [s for s, _ in groups], "Median label order")
        win = fit_source(x[train.index], train)
        med = fit_source(medians, subjects)
        params = {
            f"{arm}_{key}": val
            for arm, state in (("window", win), ("median", med))
            for key, val in zip(("mean", "scale", "coef"), state)
        }
        np.savez_compressed(out / f"fold_{k}.npz", classes=CLASSES, **params)
        audit.append(
            dict(
                outer=k,
                train="|".join(subjects.subject),
                held="|".join(sorted(test.subject.unique())),
                train_windows=len(train),
                test_windows=len(test),
            )
        )
        for sid, g in test.groupby("subject"):
            z = x[g.index]
            center = np.median(z, axis=0, keepdims=True)
            values = {
                "window": probabilities(z, win).mean(axis=0),
                "window_fit_median_input": probabilities(center, win)[0],
                "median": probabilities(center, med)[0],
            }
            for arm, prob in values.items():
                results.append(
                    dict(
                        arm=arm,
                        subject=sid,
                        test_fold=k,
                        windows=len(g),
                        prediction=CLASSES[prob.argmax()],
                        **dict(zip(C, prob)),
                    )
                )
        print(
            f"Fold {k} complete, {len(subjects)} train and {test.subject.nunique()} test participants",
            flush=True,
        )
    pd.DataFrame(audit).to_csv(out / "split_audit.csv", index=False)
    return pd.DataFrame(results).merge(p, on=["subject", "test_fold"], how="left", validate="many_to_one")


def report(p, rows, results, out):
    old = pd.read_csv(rest.BASE).query("condition=='eyes_closed'").drop(columns="condition")
    data = pd.concat([results, old.assign(arm="historical")], ignore_index=True)
    y = p.diagnosis
    metrics, hits = [], {}
    changes = p.copy()
    for name, g in data.groupby("arm"):
        g = g.sort_values("subject").reset_index(drop=True)
        pd.testing.assert_frame_equal(g[KEY], p, check_dtype=False)
        require(
            g[C].ge(0).all().all()
            and np.allclose(g[C].sum(axis=1), 1, rtol=0, atol=1e-6)
            and g[C].idxmax(axis=1).eq(g.prediction).all(),
            "Invalid probabilities",
        )
        diff = g.windows - g.subject.map(rows.subject.value_counts())
        if name == "historical":
            require(diff.ge(0).all() and diff.sum() == 216 and diff.gt(0).sum() == 9, "Reference coverage")
            changes["removed_windows"] = diff
        else:
            require(diff.eq(0).all(), "Changed window count")
        changes[name] = g.prediction
        hits[name] = g.prediction.eq(y)
        r = hits[name].groupby(y).mean()
        metrics.append(
            dict(
                arm=name,
                participants=len(p),
                correct=int(hits[name].sum()),
                balanced_accuracy=r.mean(),
                **{"recall_" + c: r[c] for c in C},
            )
        )
    changes["corrected"] = hits["window"] & ~hits["historical"]
    changes["lost"] = ~hits["window"] & hits["historical"]
    contrasts = pd.DataFrame([dict(left=a, right=b, **delta(hits[a], hits[b], y)) for a, b in PAIRS])
    data.to_csv(out / "participant_predictions.csv", index=False)
    changes.to_csv(out / "participant_changes.csv", index=False)
    pd.crosstab(y, changes.window).reindex(index=C, columns=C, fill_value=0).to_csv(out / "confusion.csv")
    scores = pd.DataFrame(metrics)
    scores.to_csv(out / "metrics.csv", index=False)
    contrasts.to_csv(out / "comparisons.csv", index=False)
    print(scores.to_string(index=False))
    print(contrasts.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--verify-data", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    require(all(digest(path) == pin for path, pin in PINS.items()), "Changed study input")
    p, w, overlaps, hashes = rest.manifests()
    require(
        len(hashes) == len(set(hashes.values())) == 73 and all(s.startswith(REST + "/") for s in hashes),
        "Resting files",
    )
    windows = w[w.seconds == 2].reset_index(drop=True)
    frozen = pd.read_csv(SUPPORT).query("seconds==2").reset_index(drop=True)
    pd.testing.assert_frame_equal(windows, frozen)
    rows = windows.join(p.set_index("subject"), on="subject", validate="many_to_one")
    for k in rest.FOLDS:
        partition(p, rows, k)
    print(
        f"Verified {len(rows)} fixed 2 s intervals, {len(hashes)} raw files, five participant splits.",
        flush=True,
    )
    if args.verify_data:
        return
    out = OUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_full")
    out.mkdir(parents=True)
    print(out, flush=True)
    sources = {
        Path(v.__file__).resolve()
        for v in list(sys.modules.values())
        if getattr(v, "__file__", None) and Path(v.__file__).resolve().parent == ROOT / "scripts"
    }
    meta = dict(
        status="running",
        mode="full",
        parent_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        primary="window minus frozen historical, pooled participant balanced accuracy",
        control="Median-input predictions from window fit and from separate median fit",
        preprocessing="ds004504 raw, mask suspect and all overlap intervals, 7 s guard, 0.5-45 Hz, CAR",
        features="Natural log absolute Hann periodogram bandpower, band then channel",
        fit="Fixed multinomial logistic regression, unit weight per training participant, L2=1, training-only scaling",
        evaluation="Five original outer folds, mean window probabilities or per-participant median log features, argmax",
        bootstrap=dict(seed=42, replicates=20000, strata="diagnosis"),
        classes=C,
        channels=rest.CHANNELS,
        bands=BANDS,
        fs=FS,
        raw_sha256=hashes,
        inputs_lf_sha256={q.relative_to(ROOT).as_posix(): h for q, h in PINS.items()},
        scripts_lf_sha256={q.relative_to(ROOT).as_posix(): digest(q) for q in sorted(sources)},
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
    )

    def save():
        (out / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")

    save()
    rows.to_csv(out / "resting_windows.csv", index=False)
    x = features(rows, overlaps)
    predictions = evaluate(p, rows, x, out)
    report(p, rows, predictions, out)
    meta.update(status="complete", seconds=time.perf_counter() - start)
    save()
    print("Completed", out)


if __name__ == "__main__":
    main()
