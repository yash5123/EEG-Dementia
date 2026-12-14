"""Resting connectivity duration study with nested participant folds and time-matched controls."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import train_resting_riemann as rest
import numpy as np
import pandas as pd
import scipy
import torch

import train_connectivity_cdan as cnn
from analyze_emg_complementarity import require, digest, delta
from eeg_signal import FS, prepare_signal, read_signal
from train_bandpower_baseline import CLASSES, ROOT, REST, TABLES, OUTPUTS, checksum
from train_masked_emg import write_json

OUT = OUTPUTS / "resting_connectivity"
WIDTHS = rest.WIDTHS
MAIN = [f"{s}s" for s in WIDTHS]
CONTROLS = [f"2s_for_{s}s" for s in WIDTHS[1:]]
BLOCK_SIZE = {name: s // 2 for name, s in zip(CONTROLS, WIDTHS[1:])}
ARMS = MAIN + CONTROLS
C = CLASSES.tolist()
KEY = ["subject", "diagnosis", "test_fold"]
DRAWS = 16


def layouts(people, windows):
    base = windows[windows.seconds == 2].reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(base[["subject", "start_sample"]])
    require(idx.is_unique, "Duplicate resting windows")
    arms = {}
    for s in WIDTHS:
        rows = windows[windows.seconds == s].reset_index(drop=True)
        parts = []
        for offset in range(0, s, 2):
            part = idx.get_indexer(
                pd.MultiIndex.from_arrays([rows.subject, rows.start_sample + offset * FS])
            )
            require((part >= 0).all(), "Unsupported sample or gap")
            parts.append(part)
        ids = np.column_stack(parts)
        require(
            np.unique(ids).size == ids.size and (np.diff(ids, axis=1) == 1).all(),
            "Noncontiguous or reused time",
        )
        arms[f"{s}s"] = (rows, ids)
        if s > 2:
            short = ids.reshape(-1, 1)
            arms[f"2s_for_{s}s"] = (base.iloc[short[:, 0]].reset_index(drop=True), short)
    for name, (rows, ids) in arms.items():
        g = rows.join(people.set_index("subject"), on="subject", validate="many_to_one").assign(
            dataset=REST
        )
        require(
            g.subject.nunique() == 73
            and g.groupby("subject").size().min() >= DRAWS
            and not g.isna().any().any()
            and g.end_sample.sub(g.start_sample).eq(2 * FS * ids.shape[1]).all(),
            "Invalid resting layout",
        )
        arms[name] = (g, ids)
    return arms


def fill_cache(cache, base, overlaps):
    inv = (
        pd.read_csv(TABLES / "recordings.csv")
        .query("dataset==@REST and source=='raw'")
        .set_index("subject")
    )
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("dataset==@REST and source=='raw'")
    for sid, g in base.groupby("subject"):
        rec = inv.loc[sid]
        _, x, names = read_signal(rec)
        require(
            names == rest.CHANNELS
            and rec.diagnosis == g.diagnosis.iloc[0]
            and rec.channels_match
            and rec.group_match
            and rec.header_dimensions_match,
            sid + " metadata",
        )
        shared, _, bad, y = prepare_signal(x, overlaps.loc[sid], flags[flags.subject == sid], False)
        for r in g.itertuples():
            a, b = r.start_sample, r.end_sample
            z = y[:, a:b]
            require(
                z.shape == (19, 2 * FS) and np.isfinite(z).all() and not (shared[a:b] | bad[a:b]).any(),
                sid + " unsafe resting interval",
            )
            cache[r.Index] = (z - z.mean(axis=0)) / 20.0
    cache.flush()


class Restricted:
    """Allow only the assigned rows, assembling each input from adjacent raw-timeline blocks."""

    def __init__(self, cache, ids, rows):
        self.cache = cache
        self.ids = ids
        self.allowed = np.zeros(len(ids), dtype=bool)
        self.allowed[rows.index] = True
        self.shape = (len(ids), 19, 2 * FS * ids.shape[1])

    def __getitem__(self, indices):
        ix = np.asarray(indices)
        require(
            ix.ndim == 1 and ix.dtype.kind in "iu" and (ix >= 0).all()
            and (ix < len(self.allowed)).all() and self.allowed[ix].all(),
            "Forbidden participant access",
        )
        blocks = self.cache[self.ids[ix]]
        return blocks.transpose(0, 2, 1, 3).reshape(len(ix), 19, -1)


def partition(rows, people, outer, inner):
    train, ev, held = rest.split(people, outer, inner)
    src = rows[rows.subject.isin(people.subject.iloc[train])]
    val = rows[rows.subject.isin(people.subject.iloc[ev])]
    require(
        set(src.subject) == set(people.subject.iloc[train])
        and set(val.subject) == set(people.subject.iloc[ev])
        and not set(src.subject) & set(val.subject)
        and not src.test_fold.isin([outer, inner]).any()
        and val.test_fold.eq(inner or outer).all()
        and (not inner or not set(val.subject) & set(people.subject.iloc[held]))
        and src.dataset.eq(REST).all()
        and val.dataset.eq(REST).all(),
        "Participant isolation",
    )
    return src, val


def audit_splits(arms, people, *, split=partition):
    records = []
    for arm, (rows, ids) in arms.items():
        for outer in rest.FOLDS:
            for inner in (0, *rest.FOLDS):
                if inner == outer:
                    continue
                train, val = split(rows, people, outer, inner)
                held = rows[rows.test_fold == outer]
                blocked = np.union1d(ids[val.index], ids[held.index])
                require(not np.intersect1d(ids[train.index], blocked).size, "Shared EEG samples")
                if arm in BLOCK_SIZE:
                    size = BLOCK_SIZE[arm]
                    long_rows, long_ids = arms[f"{size * 2}s"]
                    for g, reference in zip((train, val), split(long_rows, people, outer, inner)):
                        require(
                            np.array_equal(ids[g.index].reshape(-1, size), long_ids[reference.index]),
                            "Different EEG support in matched control",
                        )

                def subjects(g):
                    return "|".join(sorted(g.subject.unique()))

                records.append(
                    dict(
                        arm=arm,
                        outer=outer,
                        inner=inner,
                        train=subjects(train),
                        evaluate=subjects(val),
                        held=subjects(held),
                        train_windows=len(train),
                        evaluation_windows=len(val),
                    )
                )
    return pd.DataFrame(records)


def run_fold(cache, people, layout, outer, arm, device, smoke, out, signature, *, split=partition):
    folder = out / arm / f"fold_{outer}"
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "complete.json"
    files = ["models.pt", "validation.csv", "predictions.csv"]
    if done.exists():
        saved = json.loads(done.read_text())
        require(
            (saved["signature"], saved["arm"], saved["outer"]) == (signature, arm, outer)
            and all(checksum(folder / name) == saved["sha256"][name] for name in files),
            "Resume mismatch",
        )
        print("Reusing", arm, outer, flush=True)
        return
    start = time.perf_counter()
    rows, ids = layout

    def fit(src, val, epochs, seed):
        labels = np.full(len(rows), -1, dtype=np.int64)
        labels[src.index] = pd.Categorical(src.diagnosis, categories=C).codes
        require((labels >= 0).sum() == len(src), "Label access")
        return cnn.fit_fold(
            torch,
            Restricted(cache, ids, src),
            src,
            None,
            val,
            labels,
            epochs,
            device,
            seed,
            mode="rest_only",
            balanced=True,
            alpha_sim_prob=0.0,
            src_per_person=DRAWS,
            rest_block_size=BLOCK_SIZE.get(arm, 1),
            validation_cache=Restricted(cache, ids, val) if val is not None else None,
        )

    history = []
    for inner in rest.FOLDS:
        if inner == outer:
            continue
        src, val = split(rows, people, outer, inner)
        seed = cnn.SEED + outer * 10 + inner
        model, hist = fit(src, val, 1 if smoke else cnn.MAX_EPOCHS, seed)
        del model
        history.extend(dict(inner=inner, seed=seed, **h) for h in hist)
        if smoke:
            break
    table = pd.DataFrame(history)
    scores = table.pivot(index="inner", columns="epoch", values="balanced_accuracy").to_numpy()
    require(
        np.isfinite(scores).all()
        and np.isfinite(table.source_loss).all()
        and scores.shape == ((1, 1) if smoke else (4, cnn.MAX_EPOCHS)),
        "Invalid validation scores",
    )
    curve = cnn.smooth_scores(scores)
    chosen = int(curve.argmax()) + 1
    table.to_csv(folder / "validation.csv", index=False)
    src, test = split(rows, people, outer, 0)
    seeds = [cnn.SEED + outer * 100 + i for i in range(1 if smoke else 3)]
    models = [fit(src, None, chosen, seed)[0] for seed in seeds]
    torch.save(
        {str(seed): {k: v.cpu() for k, v in m.state_dict().items()} for seed, m in zip(seeds, models)},
        folder / "models.pt",
    )
    pred, _ = cnn.predict_models(torch, models, Restricted(cache, ids, test), test, device)
    pred.to_csv(folder / "predictions.csv", index=False)
    elapsed = time.perf_counter() - start
    write_json(
        done,
        dict(
            signature=signature,
            outer=outer,
            arm=arm,
            epochs=chosen,
            seeds=seeds,
            selection_score=float(curve.max()),
            seconds=elapsed,
            sha256={n: checksum(folder / n) for n in files},
        ),
    )
    print(f"{arm} fold {outer} complete, {chosen} refit epochs, {elapsed:.1f}s", flush=True)


def report(out, people, arms, folds, smoke):
    expected = people[people.test_fold.isin(folds)].reset_index(drop=True)
    histories, choices, predictions = [], [], []
    for k in folds:
        options = {}
        for arm in ARMS:
            folder = out / arm / f"fold_{k}"
            info = json.loads((folder / "complete.json").read_text())
            hist = pd.read_csv(folder / "validation.csv")
            curve = cnn.smooth_scores(
                hist.pivot(index="inner", columns="epoch", values="balanced_accuracy").to_numpy()
            )
            require(
                np.isclose(curve.max(), info["selection_score"], atol=1e-10)
                and np.isclose(curve[info["epochs"] - 1], curve.max(), atol=1e-10),
                "Epoch selection mismatch",
            )
            histories.append(hist.assign(outer=k, arm=arm))
            choices.append(dict(outer=k, arm=arm, epochs=info["epochs"], inner_ba=info["selection_score"]))
            if arm in MAIN:
                options[arm] = info["selection_score"]
        winner = max(MAIN, key=lambda a: round(options[a], 12))
        for arm in ARMS:
            pred = pd.read_csv(out / arm / f"fold_{k}" / "predictions.csv")
            require(pred.test_fold.eq(k).all(), "Wrong prediction fold")
            predictions.append(pred.assign(arm=arm, model=arm))
            if arm == winner:
                predictions.append(pred.assign(arm="nested", model=arm))
    pd.concat(histories).to_csv(out / "validation_history.csv", index=False)
    pd.DataFrame(choices).to_csv(out / "selection.csv", index=False)
    data = pd.concat(predictions, ignore_index=True)
    metrics = []
    hit = {}
    for arm, g in data.groupby("arm"):
        g = g.sort_values("subject").reset_index(drop=True)
        pd.testing.assert_frame_equal(g[KEY], expected, check_dtype=False)
        require(
            g[C].ge(0).all().all()
            and np.allclose(g[C].sum(axis=1), 1, rtol=0, atol=2e-6)
            and g[C].idxmax(axis=1).eq(g.prediction).all(),
            "Invalid probabilities",
        )
        if arm != "nested":
            counts = arms[arm][0].groupby("subject").size()
            require(g.subject.map(counts).eq(g.windows).all(), "Wrong window count")
        hit[arm] = g.prediction.eq(g.diagnosis)
        r = hit[arm].groupby(g.diagnosis).mean()
        metrics.append(
            dict(
                arm=arm,
                condition="eyes_closed",
                participants=len(g),
                correct=int(hit[arm].sum()),
                balanced_accuracy=r.mean(),
                **{"recall_" + c: r[c] for c in C},
            )
        )
    require(set(hit) == set(ARMS + ["nested"]), "Missing arm")
    data.to_csv(out / "participant_predictions.csv", index=False)
    if smoke:
        print("Smoke checks passed for every duration and control. No research estimates.")
        return
    pairs = [("nested", "2s")] + [(a, "2s") for a in MAIN[1:]] + list(zip(MAIN[1:], CONTROLS))
    contrasts = pd.DataFrame(
        [dict(left=a, right=b, **delta(hit[a], hit[b], expected.diagnosis)) for a, b in pairs]
    )
    contrasts.to_csv(out / "comparisons.csv", index=False)
    scores = pd.DataFrame(metrics)
    scores.to_csv(out / "metrics.csv", index=False)
    print(scores.to_string(index=False))
    print(contrasts.to_string(index=False))


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("train", "smoke", "verify-data"):
        action.add_argument("--" + name, action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    require(not args.resume or args.train, "Resume requires --train")
    require(args.verify_data or args.device == "cpu" or torch.cuda.is_available(), "CUDA unavailable")
    return args


def main():
    args = parse_args(__doc__)
    people, windows, overlaps, hashes = rest.manifests()
    require(len(hashes) == 73 and all(p.startswith(REST + "/") for p in hashes), "Resting inventory")
    arms = layouts(people, windows)
    audit = audit_splits(arms, people)
    require(len(audit) == 175, "Missing split checks")
    print("Verified 73 participants, 7 layouts and 175 partitions. Building resting cache.", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        base = arms["2s"][0]
        cache = np.memmap(Path(tmp) / "rest.bin", mode="w+", dtype="float32", shape=(len(base), 19, 2 * FS))
        try:
            fill_cache(cache, base, overlaps)
            if args.verify_data:
                print("Verified every resting input and support.")
                return
            train(args, people, windows, arms, hashes, audit, cache)
        finally:
            cnn.close_memmap(cache)


def train(
    args, people, windows, arms, hashes, audit, cache, *,
    root=OUT, split=partition, summarize=report, study=None,
):
    folds = [1] if args.smoke else list(rest.FOLDS)
    names = ARMS if study is None else list(arms)
    scripts = {
        Path(v.__file__).resolve()
        for v in list(sys.modules.values())
        if getattr(v, "__file__", None) and Path(v.__file__).resolve().parent == ROOT / "scripts"
    }
    protocol = dict(
        mode="smoke" if args.smoke else "full",
        folds=folds,
        arms=names,
        classes=C,
        windows_per_draw={a: BLOCK_SIZE.get(a, 1) for a in names},
        scheduler="CosineAnnealingLR with fixed horizon for inner fits and refits",
        horizon_epochs=cnn.MAX_EPOCHS,
        preprocessing="ds004504 raw, 0.5-45 Hz, 7 s guards, exclude candidate overlaps, CAR / 20",
        architecture="rest_only temporal, spectral and Pearson connectivity, no harmonic notch or alpha simulation",
        fs=FS,
        channels=rest.CHANNELS,
        bands=cnn.CLEAN_BAND_EDGES_HZ,
        seed=cnn.SEED,
        refit_seeds=1 if args.smoke else 3,
        epochs=1 if args.smoke else cnn.MAX_EPOCHS,
        draws_per_subject=DRAWS,
        balanced=True,
        batch=cnn.BATCH,
        lr=0.0005,
        weight_decay=0.02,
        bootstrap=dict(seed=42, replicates=20000, strata="diagnosis"),
        raw_sha256=hashes,
        inputs_lf_sha256={p.relative_to(ROOT).as_posix(): h for p, h in rest.PINS.items()},
        scripts_lf_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(scripts)},
        device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        scipy=scipy.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
    )
    if study is None:
        protocol.update(
            primary="nested minus 2s, pooled participant balanced accuracy",
            selection="Highest smoothed mean inner participant BA, round 12 decimals, ties prefer shorter duration",
            controls="2s_for_Ns splits each sampled Ns block into 2s pieces in the same update",
        )
    else:
        protocol.update(study)
    signature = sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if args.resume:
        out = args.resume.resolve()
        require(out.parent == root.resolve() and out.name.endswith("_full"), "Wrong resume path")
        meta = json.loads((out / "run.json").read_text())
        require(
            meta["signature"] == signature and meta["status"] == "running",
            "Changed protocol or finished run",
        )
    else:
        out = root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + protocol["mode"])
        out.mkdir()
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
        meta = dict(**protocol, signature=signature, commit=commit, status="running")
        write_json(out / "run.json", meta)
    print(out, flush=True)
    audit.to_csv(out / "split_audit.csv", index=False)
    windows.to_csv(out / "resting_windows.csv", index=False)
    for outer in folds:
        for arm in names:
            run_fold(
                cache, people, arms[arm], outer, arm, torch.device(args.device), args.smoke, out, signature,
                split=split,
            )
    summarize(out, people, arms, folds, args.smoke)
    meta.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(out / "run.json", meta)
    print("Completed", out, flush=True)


if __name__ == "__main__":
    main()
