"""Locked LOSO comparison with Original. Use --fir-e for Experiment E alone, otherwise Strict."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import scipy
import torch

import train_recovery_emg as recovery
from run_loso_comparison import (
    CLASS_LIST as C,
    LOSO_KEY as KEY,
    paired_bootstrap_by_subject,
    predict_models_cached,
    train_spectral_paired_seed,
)
from train_recovery_emg import (
    CHANNELS,
    OUTPUTS,
    PACKED,
    PHOTO,
    REST,
    ROOT,
    SEED,
    SAMPLES,
    aggregate_windows,
    build_lateral_profile,
    check,
    close_memmap,
)

ARCHIVE = ROOT / "results/loso_comparison/20261212T065458497584Z_full"
PIN = {
    "run.json": "1bd369b4369a9b1b4430d5862365733478b3d03a1386e756c13fc07225cf6a96",
    "fold_timings.csv": "0b43462c6774eb5a8da715b8af6725387f6750915e3afc837201aafc4676574c",
    "participant_predictions.csv": "b1423172a6b5fa8b3b4cc2f3f92992e8a3e4cf2c8e0f9913b15ba0d552b88ec4",
    "photic_window_predictions.csv": "e3d020ce48ef24ca321dde948cab46fbfb5b168c7b1ddfbb3048c95abc0fe2b3",
}
OUTPUT = OUTPUTS / "loso_emg_original_strict"
FIR_RUN = ROOT / "results/filter_consistency/20261214T083216419099Z_full"
FIR_PINS = {
    FIR_RUN / "run.json": "51c449d36a473144f837d92b2a4feed32673de00c9c6231cc806d8f842910937",
    FIR_RUN / "fir_range_flags.csv": "41504cfaa93c9e608d952d4df452d1ebef68d9de527d1952381a413819382081",
    FIR_RUN / "matched_windows.csv": "4b7bc61d74503408405f4aa4e2a77483e0498ba07f9ea7eebbecc6eb7d00e209",
}
PRIMARY = "photic_equal_rate"
CONDITIONS = [PRIMARY, "photic", "eyes_closed", "eyes_closed_matched"]
COORDS = ["subject", "start_sample", "end_sample", "nominal_hz"]
SCHEDULE = dict(
    refit_seeds=5,
    ref_epochs=8,
    spectral_epochs=25,
    spectral_swa_start=17,
    learning_rate=0.0005,
    emg_consistency_weight=0.5,
)


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def fir_rows():
    from train_filter_consistency import m

    for path, expected in FIR_PINS.items():
        check(digest(path) == expected, "Changed Experiment E input " + path.name)
    _, rest, photo, matched, _ = m.data()
    pd.testing.assert_frame_equal(
        matched.reset_index(drop=True), pd.read_csv(FIR_RUN / "matched_windows.csv"), check_dtype=False
    )
    rows = pd.concat([rest, photo], verify_integrity=True)
    check(rows.end_sample.sub(rows.start_sample).eq(1000).all(), "Invalid 2 s window")
    return rows, matched


def build_fir_cache(rows, path):
    from train_filter_consistency import m, reflected

    hashes = m.verify_files(rows)
    check(
        hashes == json.loads((FIR_RUN / "run.json").read_text())["raw_sha256"], "Experiment E data changed"
    )
    inventory = (
        pd.read_csv(recovery.TABLES / "recordings.csv")
        .query("source=='raw'")
        .set_index(["subject", "dataset"])
    )
    flags = pd.read_csv(FIR_RUN / "fir_range_flags.csv")
    keys = ["subject", "dataset", "start_sample"]
    expected = flags[(flags.dataset == REST) | flags.packed]
    observed = []
    cache = np.memmap(path, dtype="float32", mode="w+", shape=(len(rows), 19, 1000))
    try:
        for (sid, ds), group in rows.groupby(["subject", "dataset"]):
            rec = inventory.loc[sid, ds]
            _, raw, names = recovery.read_signal(rec)
            check(names == CHANNELS and group.diagnosis.eq(rec.diagnosis).all(), sid + " raw metadata")
            for row in group.itertuples():
                z = reflected(raw[:, row.start_sample : row.end_sample])
                check(np.isfinite(z).all(), sid + " nonfinite FIR input")
                if not recovery.tests(z)[0]:
                    observed.append((sid, ds, row.start_sample))
                cache[row.Index] = (z - z.mean(axis=0)) / 20.0
        # Preserve the original eligibility mask, including the flags recorded in Experiment E.
        check(
            sorted(observed) == sorted(expected[keys].itertuples(index=False, name=None)),
            "FIR flags changed",
        )
        cache.flush()
    finally:
        close_memmap(cache)
    return hashes


def cohort(fir_e=False):
    if fir_e:
        rows, matched = fir_rows()
    else:
        frames, _, matched = recovery.load_data()
        rows = frames["strict"].copy()
    rows["matched"] = rows.index.isin(matched.index)
    rows = rows.reset_index(drop=True)
    people = rows[["subject", "diagnosis"]].drop_duplicates().sort_values("subject").reset_index(drop=True)
    check(
        len(people) == people.subject.nunique() == 73 and C == ["AD", "FTD", "HC"] and SEED == 42, "Cohort"
    )
    people["test_fold"] = people.index + 1
    rows["test_fold"] = rows.subject.map(people.set_index("subject").test_fold)
    check(rows.matched.sum() == 221 and rows.loc[rows.matched, "dataset"].eq(REST).all(), "Controls")
    return rows, people


def partition(rows, k):
    held = rows[rows.test_fold == k]
    src, tgt, _ = recovery.split(rows, None, k)
    ids = set(held.subject)
    check(
        len(ids) == 1
        and len(set(src.subject)) == 72
        and set(src.subject) == set(tgt.subject)
        and ids.isdisjoint(src.subject)
        and "diagnosis" not in tgt
        and set(held.dataset) == {REST, PHOTO}
        and held.matched.any()
        and rows.index.equals(pd.RangeIndex(len(rows)))
        and len(src) + len(tgt) + len(held) == len(rows),
        "Invalid LOSO partition",
    )
    return src, tgt, held


def validate_probs(g):
    x = g[C].to_numpy(float)
    check(
        np.isfinite(x).all()
        and (x >= 0).all()
        and (x <= 1).all()
        and np.allclose(x.sum(axis=1), 1, atol=2e-6, rtol=0),
        "Invalid probabilities",
    )


def validate(pred, windows, people, expected):
    validate_probs(pred)
    validate_probs(windows)
    check(
        len(pred) == 4 * len(people)
        and set(pred.condition) == set(CONDITIONS)
        and pred.prediction.eq(pred[C].idxmax(axis=1)).all(),
        "Bad predictions",
    )
    expected = expected[COORDS].merge(people, on="subject", validate="many_to_one")
    cols = COORDS + ["diagnosis", "test_fold"]

    def ordered(g):
        return g[cols].sort_values(COORDS).reset_index(drop=True)

    pd.testing.assert_frame_equal(ordered(windows), ordered(expected), check_dtype=False)
    for cond in CONDITIONS:
        g = pred[pred.condition == cond].sort_values("subject").reset_index(drop=True)
        pd.testing.assert_frame_equal(g[KEY], people[KEY].reset_index(drop=True), check_dtype=False)
        if cond in (PRIMARY, "photic"):
            pooled = aggregate_windows(windows, equal_rate=cond == PRIMARY)
            check(
                np.allclose(pooled[C], g[C], rtol=0, atol=2e-6) and pooled.windows.eq(g.windows).all(),
                "Inconsistent window pooling",
            )


def original(people):
    for file, h in PIN.items():
        check(digest(ARCHIVE / file) == h, "Changed reference " + file)
    meta = json.loads((ARCHIVE / "run.json").read_text())
    check(
        meta["mode"] == "full" and meta["folds_completed"] == 73 and SCHEDULE.items() <= meta.items(),
        "Incompatible reference schedule",
    )
    for path, h in meta["file_sha256"].items():
        if path.startswith("baseline_inputs/"):
            check(digest(ROOT / path) == h, "Changed historical input " + path)

    def read(name):
        data = pd.read_csv(ARCHIVE / name)
        return data[data.arm == "spectral_emg_robust"].copy()

    timings = read("fold_timings.csv").sort_values("outer")
    check(
        timings.subject.tolist() == people.subject.tolist()
        and timings.outer.tolist() == people.test_fold.tolist()
        and timings.seeds.eq(5).all()
        and timings.epochs.eq(25).all()
        and timings.swa_start.eq(17).all(),
        "Incompatible LOSO fold IDs or refits",
    )
    pred = read("participant_predictions.csv")
    validate(pred, read("photic_window_predictions.csv"), people, pd.read_csv(PACKED))
    return pred, meta["raw_sha256"]


def fit_fold(cache, rows, k, device, cfg):
    start = time.perf_counter()
    src, tgt, held = partition(rows, k)
    # A compact training tensor has no rows for the held participant.
    idx = torch.as_tensor(np.r_[src.index, tgt.index], device=device)
    train = cache.index_select(0, idx)
    src = src.reset_index(drop=True)
    tgt = tgt.reset_index(drop=True)
    tgt.index += len(src)
    labels = torch.full((len(train),), -1, dtype=torch.long, device=device)
    labels[: len(src)] = torch.tensor([C.index(x) for x in src.diagnosis], device=device)
    prior = build_lateral_profile(torch, CHANNELS, device)
    models = []
    seeds = [SEED + k * 100 + i for i in range(cfg["refit_seeds"])]
    for seed in seeds:
        models.append(
            train_spectral_paired_seed(
                torch,
                train,
                labels,
                src,
                tgt,
                prior,
                epochs=cfg["spectral_epochs"],
                swa_start=cfg["spectral_swa_start"],
                ref_epochs=cfg["ref_epochs"],
                device=device,
                seed=seed,
                emg_robust=True,
                lr=cfg["learning_rate"],
                emg_cons_weight=cfg["emg_consistency_weight"],
            )
        )
    del train
    preds = []
    for condition, subset in [
        ("eyes_closed", held[held.dataset == REST]),
        ("eyes_closed_matched", held[held.matched]),
        ("photic", held[held.dataset == PHOTO]),
    ]:
        p, w = predict_models_cached(torch, models, cache, subset, device)
        preds.extend(p.assign(condition=condition).to_dict("records"))
    w[COORDS[1:]] = subset[COORDS[1:]]
    p = aggregate_windows(w, equal_rate=True)
    preds.extend(p.assign(condition=PRIMARY).to_dict("records"))
    return dict(
        fold=k,
        subject=held.subject.iloc[0],
        seeds=seeds,
        elapsed_seconds=time.perf_counter() - start,
        predictions=preds,
        windows=w.to_dict("records"),
    )


def worker(rank, workers, todo, rows, cache_path, out, device, cfg, signature, samples):
    torch.set_num_threads(1)
    mem = np.memmap(cache_path, mode="c", dtype=np.float32, shape=(len(rows), 19, samples))
    cache = torch.from_numpy(mem).to(device)
    for k in todo[rank::workers]:
        result = fit_fold(cache, rows, k, device, cfg)
        write_json(out / "folds" / f"{k:02d}.json", dict(signature=signature, **result))
        print(
            f"Fold {k:02d}/73 {result['subject']} complete in {result['elapsed_seconds']:.1f}s", flush=True
        )


def report(out, people, rows, ref, cfg, signature, smoke, *, fir_e=False):
    parts = []
    for r in people.itertuples():
        k = r.test_fold
        part = json.loads((out / "folds" / f"{k:02d}.json").read_text())
        check(
            part["signature"] == signature
            and part["fold"] == k
            and part["subject"] == r.subject
            and part["seeds"] == [SEED + k * 100 + i for i in range(cfg["refit_seeds"])]
            and all(row["subject"] == r.subject for row in part["predictions"] + part["windows"]),
            "Incompatible result shard",
        )
        parts.append(part)
    candidate = pd.DataFrame([p for part in parts for p in part["predictions"]])
    w = pd.DataFrame([p for part in parts for p in part["windows"]])
    validate(candidate, w, people, rows[(rows.dataset == PHOTO) & rows.subject.isin(people.subject)])
    w.to_csv(out / ("fir_e_photic_windows.csv" if fir_e else "strict_photic_windows.csv"), index=False)
    pd.DataFrame(
        [
            {k: v for k, v in p.items() if k in ("fold", "subject", "elapsed_seconds", "seeds")}
            for p in parts
        ]
    ).to_csv(out / "fold_timings.csv", index=False)
    keys = KEY + ["condition"]

    def align(df):
        aligned = df.set_index(keys).sort_index()[C]
        check(aligned.index.is_unique, "Duplicate participant condition")
        return aligned

    a = align(ref[ref.subject.isin(people.subject)])
    b = align(candidate)
    check(a.index.equals(b.index), "Mismatched held-out predictions")
    scores, predictions, changes, contrasts = [], [], [], {}
    arms = (
        [("original", a), ("E", b)]
        if fir_e
        else [("original", a), ("strict", b), ("original_strict", (a + b) / 2)]
    )
    for arm, prob in arms:
        df = prob.reset_index()
        validate_probs(df)
        df["prediction"] = df[C].idxmax(axis=1)
        predictions.append(df.assign(arm=arm))
        for cond, g in df.groupby("condition"):
            hits = g.prediction.eq(g.diagnosis)
            recall = hits.groupby(g.diagnosis).mean()
            scores.append(
                dict(
                    arm=arm,
                    condition=cond,
                    participants=len(g),
                    correct=int(hits.sum()),
                    balanced_accuracy=recall.mean(),
                    **{"recall_" + c: recall[c] for c in C},
                )
            )
    for cond in CONDITIONS:
        groups = [p[p.condition == cond].reset_index(drop=True) for p in predictions]
        change = groups[0][KEY].copy()
        change["condition"] = cond
        for g in groups:
            change[g.arm.iloc[0]] = g.prediction
        changes.append(change)
        if not smoke:
            if fir_e:
                contrasts[cond] = {"E_minus_original": paired_bootstrap_by_subject(groups[1], groups[0])}
            else:
                contrasts[cond] = {
                    g.arm.iloc[0]: paired_bootstrap_by_subject(groups[2], g) for g in groups[:2]
                }
    pd.concat(predictions).to_csv(out / "participant_predictions.csv", index=False)
    pd.concat(changes).to_csv(out / "participant_changes.csv", index=False)
    metrics = pd.DataFrame(scores)
    metrics.to_csv(out / "metrics.csv", index=False)
    if smoke:
        print("Smoke passed for three held-out participants. Scores are for software testing only.")
    else:
        write_json(out / "comparisons.json", contrasts)
        print(metrics[metrics.condition == PRIMARY].to_string(index=False))
        print(json.dumps(contrasts[PRIMARY], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("verify-data", "train", "smoke"):
        mode.add_argument("--" + flag, action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument(
        "--fir-e", action="store_true", help="Compare 2 s reflected FIR E alone with archived Original"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", type=Path, help="Incomplete full run directory")
    args = parser.parse_args()
    check(not args.resume or args.train, "Resume requires --train")
    if not args.verify_data and args.device == "cuda":
        check(torch.cuda.is_available(), "CUDA unavailable")
    output = OUTPUTS / "loso_fir_e" if args.fir_e else OUTPUT
    samples = 1000 if args.fir_e else SAMPLES
    rows, people = cohort(args.fir_e)
    ref, old_hashes = original(people)
    if args.fir_e:
        for cond, mask in [
            ("eyes_closed", rows.dataset == REST),
            ("eyes_closed_matched", rows.matched),
            ("photic", rows.dataset == PHOTO),
            (PRIMARY, rows.dataset == PHOTO),
        ]:
            counts = rows[mask].groupby("subject").size()
            observed = ref[ref.condition == cond].set_index("subject").windows.sort_index()
            check(counts.equals(observed), "Different Original and E exposure for " + cond)
    log = []
    for k in people.test_fold:
        src, tgt, held = partition(rows, k)
        for role, part in [("rest_fit", src), ("photic_adapt", tgt), ("test", held)]:
            log.append(
                dict(fold=k, role=role, subjects="|".join(sorted(part.subject.unique())), windows=len(part))
            )
    name = "FIR E 2 s" if args.fir_e else "Strict 1.6 s"
    print(f"Verified 73 LOSO splits and archived 2 s predictions. Checking {name} data.", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        path = Path(tmp) / "eeg.bin"
        if args.fir_e:
            from train_masked_emg import PINS

            pins = {**PINS, **FIR_PINS}
            hashes = build_fir_cache(rows, path)
        else:
            pins = recovery.PINNED
            cache, hashes = recovery.build_cache(rows, set(rows.index), path)
            close_memmap(cache)
        common = {k: h for k, h in hashes.items() if not k.endswith("_events.tsv")}
        check(len(common) == 219 and common.items() <= old_hashes.items(), "Different raw recordings")
        print(f"Verified {len(hashes)} EEG and event files, {len(rows)} {name} windows.", flush=True)
        if args.verify_data:
            return
        cfg = SCHEDULE.copy()
        if args.smoke:
            people = people.drop_duplicates("diagnosis").sort_values("subject").reset_index(drop=True)
            cfg.update(refit_seeds=1, ref_epochs=1, spectral_epochs=2, spectral_swa_start=2)
        mode = "smoke" if args.smoke else "full"
        scripts = {
            Path(m.__file__).resolve()
            for m in list(sys.modules.values())
            if getattr(m, "__file__", None) and Path(m.__file__).parent == ROOT / "scripts"
        }
        scripts.add(Path(__file__).resolve())
        protocol = dict(
            mode=mode,
            folds=people.test_fold.tolist(),
            schedule=cfg,
            seed_rule="42 + 100 * fold + i, i starts at zero",
            primary=PRIMARY,
            rule=(
                "E minus Original, equal rate, separate predictions without fusion"
                if args.fir_e
                else "Equal rate within each model, then arithmetic mean of probabilities 50/50"
            ),
            reference=ARCHIVE.relative_to(ROOT).as_posix(),
            reference_lf_sha256=PIN,
            inputs_lf_sha256={p.relative_to(ROOT).as_posix(): v for p, v in pins.items()},
            scripts_lf_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(scripts)},
            raw_sha256=hashes,
            device=args.device,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            paired_bootstrap=dict(seed=42, replicates=20000, strata="diagnosis"),
        )
        if args.fir_e:
            protocol.update(
                arm="E",
                initialization="scratch",
                samples=samples,
                classes=C,
                preprocessing="201-tap 40 Hz FIR, reflected 100 samples within each edge, linear detrend, CAR / 20",
                eligibility="Frozen, retain all 24829 resting and 255 packed photic windows, 221 matched rest",
                fir_run=FIR_RUN.relative_to(ROOT).as_posix(),
            )
        signature = sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        if args.resume:
            out = args.resume.resolve()
            check(out.parent == output.resolve() and out.name.endswith("_full"), "Invalid resume directory")
            meta = json.loads((out / "run.json").read_text())
            check(
                meta["signature"] == signature and meta["status"] == "running",
                "Different protocol or completed run",
            )
        else:
            out = output / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + mode)
            out.mkdir()
            (out / "folds").mkdir()
            git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
            meta = dict(
                **protocol,
                signature=signature,
                status="running",
                git_commit=git.stdout.strip(),
                workers=args.workers,
                hardware=torch.cuda.get_device_name(0) if args.device == "cuda" else platform.processor(),
            )
            write_json(out / "run.json", meta)
        print(out, flush=True)
        pd.DataFrame(log).to_csv(out / "split_audit.csv", index=False)
        rows[rows.matched].to_csv(out / "matched_windows.csv", index=False)
        todo = [k for k in people.test_fold if not (out / "folds" / f"{k:02d}.json").exists()]
        workers = min(len(todo), args.workers)
        params = (workers, todo, rows, path, out, args.device, cfg, signature, samples)
        if workers == 1:
            worker(0, *params)
        elif workers > 1:
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                os.environ[key] = "1"
            torch.multiprocessing.spawn(worker, args=params, nprocs=workers, join=True)
        report(out, people, rows, ref, cfg, signature, args.smoke, fir_e=args.fir_e)
        meta.update(
            status="complete",
            folds_completed=len(people),
            finished_utc=datetime.now(timezone.utc).isoformat(),
        )
        write_json(out / "run.json", meta)
        print("Completed", out, flush=True)


if __name__ == "__main__":
    main()
