"""Resting EEG window duration study with subject-level covariance and nested five-fold evaluation."""

from local_cohort import cohort_rules
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import helmert
from scipy.signal.windows import hann

from analyze_emg_complementarity import delta, digest, require
from compare_resting_reference_distillation import fit_balanced_multinomial_logit
from eeg_signal import FS, GUARD, prepare_signal, read_signal
from train_bandpower_baseline import BANDS, CLASSES, OUTPUTS, REST, ROOT, TABLES, inputs, verify_raw

OUT = OUTPUTS / "resting_riemann"
BASE = ROOT / "results/bandpower_baseline/20261209T054537952574Z/participant_predictions.csv"
PINS = {
    TABLES / "paired_windows.csv": "88161dc735f79094b4541e253bb201274677d3293dc7ce0c4cabf01a597d07af",
    TABLES / "participant_folds.csv": "ad6ec21df43018855520c1905f57f9aea6d139fad1e618159b2acf13be07db2a",
    TABLES / "recordings.csv": "acf62462b8b7d29af8aee4cb3b6e4c10a4f97128b751c9905ab2f264ab484866",
    TABLES / "overlaps.csv": "dbf549a5840239695b7d849f2c6d29e10b854425e2d20aeac32082df81de78f9",
    TABLES / "suspect_intervals.csv": "cf920f2135a06dce0e101506d9bc1e738b779c6436e0ea8674c249c70ce1de8a",
    TABLES / "input_integrity.csv": "c555f3a084490766b5b95375de7bef7cb51f47051c664cb10b0885615ecb6b71",
    BASE: "9a5e77ec61109d2eec92ef3c1c4bc7f0cd1e115114ec8a90ba12f52d2d92423c",
}
WIDTHS = (2, 4, 8, 10)
METHODS = ("bandpower", "mdm", "tangent", "joint")
CANDIDATES = [f"{method}_{s}s" for s in WIDTHS for method in METHODS]
FOLDS = (1, 2, 3, 4, 5)
CHANNELS = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz".split()
H = helmert(19)
SHRINK = 0.10
REG = 0.2


def manifests():
    for path, h in PINS.items():
        require(digest(path) == h, f"Changed input: {path.name}")
    rest = inputs().query("dataset==@REST").sort_values(["subject", "start_sample"])
    people = rest[["subject", "diagnosis", "test_fold"]].drop_duplicates().reset_index(drop=True)
    require(
        len(rest) == 24829
        and len(people) == people.subject.nunique() == 73
        and cohort_rules()["quarantine"] not in set(people.subject),
        "Unexpected cohort",
    )
    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    # Remove even uncertain matches, and guard both ends of every excluded interval.
    a = np.rint(rest.subject.map(overlaps.closed_start_seconds) * FS).astype(int)
    b = np.rint(rest.subject.map(overlaps.closed_end_seconds) * FS).astype(int)
    rest = rest[(rest.end_sample <= a - GUARD) | (rest.start_sample >= b + GUARD)]
    blocks = []
    for sid, g in rest.groupby("subject"):
        starts = g.start_sample.to_numpy()
        for run in np.split(starts, np.flatnonzero(np.diff(starts) != 2 * FS) + 1):
            for s in WIDTHS:
                count = s // 2
                for i in range(0, len(run) - count + 1, count):
                    start = int(run[i])
                    require(run[i + count - 1] + 2 * FS == start + s * FS, "Bridged a gap")
                    blocks.append((sid, s, start, start + s * FS))
    windows = pd.DataFrame(blocks, columns=["subject", "seconds", "start_sample", "end_sample"])
    sizes = windows.groupby(["subject", "seconds"]).size().unstack()
    require(
        sizes.index.tolist() == people.subject.tolist()
        and sizes.notna().all().all()
        and sizes.sum().tolist() == [24613, 11921, 5628, 4394],
        "Unexpected coverage",
    )
    for _, g in windows.groupby(["subject", "seconds"]):
        require(not (g.start_sample < g.end_sample.shift()).any(), "Window overlap")
    print(
        "Eligible windows per person\n" + sizes.agg(["min", "median", "max", "sum"]).to_string(), flush=True
    )
    return people, windows, overlaps, verify_raw(rest)


def sym(a):
    return (a + a.swapaxes(-2, -1)) / 2


def spectral(a, func):
    vals, vecs = np.linalg.eigh(sym(a))
    require(np.isfinite(vals).all() and (func is np.exp or vals.min() > 0), "Invalid SPD spectrum")
    return sym((vecs * func(vals)[..., None, :]) @ vecs.swapaxes(-2, -1))


def airm_mean(x):
    """Affine-invariant geometric mean per frequency band, with log-Euclidean initialization."""
    center = spectral(spectral(x, np.log).mean(axis=0), np.exp)
    for _ in range(80):
        root = spectral(center, np.sqrt)
        inv = np.linalg.inv(root)
        step = spectral(inv @ x @ inv, np.log).mean(axis=0)
        if np.linalg.norm(step) < 1e-8:
            return center
        center = sym(root @ spectral(step, np.exp) @ root)
    raise ValueError("Riemannian mean failed to converge")


def window_features(y, starts, s):
    n = s * FS
    taper = hann(n, sym=False)
    freq = np.fft.rfftfreq(n, 1 / FS)
    scale = 2 / (FS * (taper @ taper)) * (FS / n)
    logs, powers = [], []
    for offset in range(0, len(starts), 32):
        x = np.stack([y[:, a : a + n] for a in starts[offset : offset + 32]]).astype(float)
        require(x.shape[1:] == (19, n) and np.isfinite(x).all(), "Invalid filtered support")
        x -= x.mean(axis=1, keepdims=True)
        z = np.fft.rfft((x - x.mean(axis=-1, keepdims=True)) * taper, axis=-1)
        covs, bp = [], []
        for lo, hi in BANDS:
            bins = (freq >= lo) & ((freq <= hi) if hi == 45 else (freq < hi))
            band = z[:, :, bins]
            gram = (band @ band.conj().swapaxes(-1, -2)).real * scale
            bp.append(np.log(np.maximum(np.diagonal(gram, axis1=-2, axis2=-1), 1e-12)))
            # CAR removes one spatial dimension. Work in its fixed orthonormal 18-D subspace.
            cov = H @ gram @ H.T
            trace = np.trace(cov, axis1=-2, axis2=-1)
            require((trace > 0).all(), "Missing frequency band")
            covs.append((1 - SHRINK) * cov / trace[:, None, None] + SHRINK * np.eye(18) / 18)
        logs.append(spectral(np.stack(covs, axis=1), np.log))
        powers.append(np.concatenate(bp, axis=1))
    return np.concatenate(powers), np.concatenate(logs)


def extract(people, windows, overlaps):
    inv = (
        pd.read_csv(TABLES / "recordings.csv")
        .query("dataset==@REST and source=='raw'")
        .set_index("subject")
    )
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("dataset==@REST and source=='raw'")
    features = {}
    for i, (sid, g) in enumerate(windows.groupby("subject"), 1):
        require(sid == people.subject.iloc[i - 1], "Participant order")
        rec = inv.loc[sid]
        _, raw, names = read_signal(rec)
        require(
            names == CHANNELS
            and rec.diagnosis == people.diagnosis.iloc[i - 1]
            and rec.channels_match
            and rec.group_match
            and rec.header_dimensions_match,
            "Recording metadata",
        )
        shared, _, bad, y = prepare_signal(raw, overlaps.loc[sid], flags[flags.subject == sid], False)

        def store(key, power, logs):
            features.setdefault(key, []).append(
                (np.median(power, axis=0), spectral(logs.mean(axis=0), np.exp))
            )

        for s in WIDTHS:
            starts = g.loc[g.seconds == s, "start_sample"].to_numpy()
            require(
                all(not (bad[a : a + s * FS] | shared[a : a + s * FS]).any() for a in starts),
                "Excluded data included",
            )
            power, logs = window_features(y, starts, s)
            store(f"{s}s", power, logs)
            if s == 2:
                index = pd.Index(starts)
                short = (power, logs)
            else:
                chunks = (starts[:, None] + np.arange(s // 2) * 2 * FS).ravel()
                ids = index.get_indexer(chunks)
                require((ids >= 0).all() and len(set(ids)) == len(ids), "Unmatched duration control")
                store(f"2s_for_{s}s", short[0][ids], short[1][ids])
        if i % 10 == 0 or i == len(people):
            print(f"Extracted {i}/{len(people)} participants", flush=True)
    return {k: tuple(np.stack(col) for col in zip(*v)) for k, v in features.items()}


def tangent(covs, inv):
    log = spectral(inv @ covs @ inv, np.log)
    i, j = np.triu_indices(18)
    return (log[..., i, j] * np.where(i == j, 1, np.sqrt(2))).reshape(len(log), -1)


def fit_predict(training, labels, evaluation):
    """Only training subjects enter reference matrices, normalization and regression."""
    bp, cov = training
    test_bp, test_cov = evaluation
    require(len(labels) == len(bp) == len(cov) and set(labels) == set(CLASSES), "Training classes")
    state = {}

    def scale(name, x, z):
        mu = x.mean(axis=0)
        sd = x.std(axis=0)
        sd = np.where(sd > 1e-10, sd, 1) * np.sqrt(x.shape[1] / 95)
        state[name + "_mean"] = mu
        state[name + "_scale"] = sd
        return (x - mu) / sd, (z - mu) / sd

    def classify(name, x, z):
        coef = fit_balanced_multinomial_logit(x, labels, C=REG)
        state[name + "_coef"] = coef
        return z @ coef[:-1] + coef[-1]

    distances = []
    for c in CLASSES:
        inv = spectral(airm_mean(cov[labels == c]), lambda v: v**-0.5)
        state["mdm_" + c] = inv
        vals = np.linalg.eigvalsh(sym(inv @ test_cov @ inv))
        require((vals > 0).all(), "Invalid distance spectrum")
        distances.append(np.square(np.log(vals)).sum(axis=(1, 2)))
    inv = spectral(airm_mean(cov), lambda v: v**-0.5)
    state["whitener"] = inv
    a, b = scale("bandpower", bp, test_bp)
    x, z = scale("tangent", tangent(cov, inv), tangent(test_cov, inv))
    scores = {
        "bandpower": classify("bandpower", a, b),
        "mdm": -np.column_stack(distances),
        "tangent": classify("tangent", x, z),
        "joint": classify("joint", np.hstack([a, x]) / np.sqrt(2), np.hstack([b, z]) / np.sqrt(2)),
    }
    require(all(np.isfinite(v).all() for v in scores.values()), "Invalid classifier scores")
    return scores, state


def split(p, outer, inner=0):
    require(
        p.subject.is_unique and outer in FOLDS and inner in (0, *FOLDS) and outer != inner, "Invalid split"
    )
    fold = p.test_fold.to_numpy()
    fit = np.flatnonzero((fold != outer) & (fold != inner))
    evaluate = np.flatnonzero(fold == (inner or outer))
    held = np.flatnonzero(fold == outer)
    require(
        set(fold) == set(FOLDS)
        and set(p.diagnosis.iloc[fit]) == set(CLASSES)
        and set(p.diagnosis.iloc[evaluate]) == set(CLASSES)
        and not set(fit) & (set(evaluate) | set(held))
        and (not inner or not set(evaluate) & set(held)),
        "Subject isolation failed",
    )
    return fit, evaluate, held


def evaluate_split(p, features, outer, inner, log, out, selected=None):
    train, test, held = split(p, outer, inner)

    def ids(idx):
        return "|".join(p.subject.iloc[idx])

    log.append(dict(outer=outer, inner=inner, train=ids(train), evaluate=ids(test), outer_test=ids(held)))
    predictions = {}
    for duration, arrays in features.items():
        if inner and "_for_" in duration:
            continue
        scores, state = fit_predict(
            tuple(v[train] for v in arrays),
            p.diagnosis.iloc[train].to_numpy(),
            tuple(v[test] for v in arrays),
        )
        for method, values in scores.items():
            name = f"{method}_{duration}"
            predictions[name] = CLASSES[values.argmax(axis=1)]
            if name == selected:
                np.savez_compressed(
                    out / f"selected_fold_{outer}.npz", model=name, classes=CLASSES, **state
                )
    return pd.DataFrame(predictions, index=test)


def recall(y, pred):
    result = pred.eq(y).groupby(y).mean().reindex(CLASSES)
    require(result.notna().all(), "Missing diagnosis")
    return result


def evaluate(p, features, out, smoke):
    audit, validation, choices, tests = [], [], [], []
    for outer in (FOLDS[:1] if smoke else FOLDS):
        inner = [evaluate_split(p, features, outer, i, audit, out) for i in FOLDS if i != outer]
        dev = pd.concat(inner, verify_integrity=True).sort_index()
        dev_y = p.loc[p.test_fold != outer, "diagnosis"]
        require(
            dev.index.equals(dev_y.index) and set(dev) == set(CANDIDATES) and not dev.isna().any().any(),
            "Invalid inner coverage",
        )
        scores = {key: float(recall(dev_y, dev[key]).mean()) for key in CANDIDATES}
        best = max(CANDIDATES, key=lambda k: round(scores[k], 12))
        choices.extend(
            dict(outer=outer, model=k, inner_balanced_accuracy=v, selected=k == best)
            for k, v in scores.items()
        )
        validation.append(dev.join(p).assign(outer=outer))
        test = evaluate_split(p, features, outer, 0, audit, out, best)
        tests.append(test.assign(nested=test[best], selected_model=best).join(p))
        print(f"Outer fold {outer} complete. Selected {best} using training participants only.", flush=True)
    pd.DataFrame(audit).to_csv(out / "split_audit.csv", index=False)
    pd.DataFrame(choices).to_csv(out / "inner_selection.csv", index=False)
    pd.concat(validation).to_csv(out / "inner_predictions.csv", index=False)
    return pd.concat(tests, verify_integrity=True).sort_index()


def report(p, pred, out):
    require(pred.index.equals(p.index) and not pred.isna().any().any(), "Outer coverage")
    pd.testing.assert_frame_equal(pred[p.columns], p)
    archived = (
        pd.read_csv(BASE).query("condition=='eyes_closed'").sort_values("subject").reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(archived[p.columns], p)
    pred["historical_bandpower"] = archived.prediction
    y = p.diagnosis
    methods = [k for k in pred if k not in [*p.columns, "selected_model"]]
    metrics = []
    for key in methods:
        require(pred[key].isin(CLASSES).all(), "Unknown prediction")
        r = recall(y, pred[key])
        metrics.append(
            dict(
                method=key,
                participants=len(y),
                correct=int(pred[key].eq(y).sum()),
                balanced_accuracy=r.mean(),
                **{"recall_" + c: r[c] for c in CLASSES},
            )
        )
    pairs = [("nested", "bandpower_2s"), ("nested", "historical_bandpower")]
    pairs.extend((f"{m}_{s}s", f"{m}_2s_for_{s}s") for m in METHODS for s in WIDTHS[1:])
    paired = [dict(left=a, right=b, **delta(pred[a].eq(y), pred[b].eq(y), y)) for a, b in pairs]
    pred.to_csv(out / "participant_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "comparisons.csv", index=False)
    pd.crosstab(y, pred.nested).reindex(index=CLASSES, columns=CLASSES, fill_value=0).to_csv(
        out / "nested_confusion.csv"
    )
    print(
        pd.DataFrame(metrics)
        .query("method in ['nested','historical_bandpower','bandpower_2s']")
        .to_string(index=False)
    )
    print(pd.DataFrame(paired).head(2).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for action in ("verify-data", "smoke", "train"):
        mode.add_argument("--" + action, action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    people, windows, overlaps, hashes = manifests()
    require(len(hashes) == 73, "Unexpected raw file count")
    for k in FOLDS:
        for j in (0, *FOLDS):
            if j != k:
                split(people, k, j)
    print("Verified 73 resting recordings, 20 inner and 5 outer partitions.", flush=True)
    if args.verify_data:
        return
    if args.smoke:
        people = people.drop_duplicates(["test_fold", "diagnosis"]).reset_index(drop=True)
        windows = windows[windows.subject.isin(people.subject)]
    out = OUT / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ("_smoke" if args.smoke else "_full")
    )
    out.mkdir(parents=True)
    print(out, flush=True)
    import sys

    sources = {
        Path(v.__file__).resolve()
        for v in list(sys.modules.values())
        if getattr(v, "__file__", None) and Path(v.__file__).resolve().parent == ROOT / "scripts"
    }
    meta = dict(
        status="running",
        mode="smoke" if args.smoke else "full",
        git_commit=subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT
        ).stdout.strip(),
        primary="nested minus bandpower_2s, participant balanced accuracy on pooled outer predictions",
        methods=METHODS,
        selection_order=CANDIDATES,
        selection="Highest pooled inner BA rounded to 12 decimals, first on tie",
        controls="2s_for_Ns uses only complete 2 s constituents of included N s intervals, excluded from selection",
        widths_seconds=WIDTHS,
        fs=FS,
        channels=CHANNELS,
        bands_hz=BANDS,
        classes=CLASSES.tolist(),
        preprocessing="Continuous 0.5-45 Hz IIR, guard 3500 samples, exclude even candidate overlaps, CAR, Hann",
        features="Median log bandpower and log-Euclidean mean of trace-normalized shrunk 18D band covariances",
        covariance_shrinkage=SHRINK,
        geometry="Affine-invariant class means for MDM and pooled training mean for tangent",
        classifier="Balanced multinomial L2, training-only standardization, scale blocks to 95 features equivalent",
        C=REG,
        bootstrap=dict(replicates=20000, seed=42, strata="diagnosis"),
        inputs_lf_sha256={p.relative_to(ROOT).as_posix(): h for p, h in PINS.items()},
        scripts_lf_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(sources)},
        raw_sha256=hashes,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
    )

    def record():
        (out / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")

    record()
    windows.to_csv(out / "resting_windows.csv", index=False)
    windows.groupby(["subject", "seconds"]).size().unstack().to_csv(out / "window_counts.csv")
    features = extract(people, windows, overlaps)
    pred = evaluate(people, features, out, args.smoke)
    if args.smoke:
        print("Smoke test only. No research scores.")
    else:
        report(people, pred, out)
    meta.update(status="complete", seconds=time.perf_counter() - start)
    record()
    print("Completed", out, flush=True)


if __name__ == "__main__":
    main()
