"""Paired 1.6 s preprocessing comparison with fixed participant folds and resting-only selection."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
import scipy
import torch

from audit_photic_recovery import (
    CHANNELS,
    FS,
    NOTES,
    PAD,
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
from eeg_signal import GUARD
from evaluate_equal_rate_photic import KEY, aggregate_windows, paired_bootstrap_delta
from run_emg_robust_distillation import (
    BAND_EDGES_HZ,
    BATCH,
    CLASSES,
    MAX_EPOCHS,
    OUTPUTS,
    PER_PERSON,
    SEED,
    build_lateral_profile,
    close_memmap,
    fit_emg_fold,
    predict_models,
    recalls,
    smooth_scores,
)

REFERENCE = (
    ROOT / "results/spectral_paired_distill_matchedval_packed_emg_robust/20261210T110201376464Z_full"
)
PACKED = ROOT / "results/photic_coverage/packed_candidates.csv"
ARMS = {"strict": ("paired_1.6s_strict.csv", 23261, 329), "standard": ("paired_1.6s.csv", 23555, 339)}
SAMPLES = 800
INDEX = ["subject", "dataset", "support_start"]
PINNED = {
    TABLES / "paired_1.6s_strict.csv": "6dd3cfe13a66ac8bbab4cbbb878621d560f3726f8271a464a7cc48a18d1dcfcb",
    TABLES / "paired_1.6s.csv": "b8dab2e479007b7779c5460322d8044ff725f998c26222fa451ef8bacdbae93a",
    TABLES / "participant_folds.csv": "ad6ec21df43018855520c1905f57f9aea6d139fad1e618159b2acf13be07db2a",
    TABLES / "input_integrity.csv": "c555f3a084490766b5b95375de7bef7cb51f47051c664cb10b0885615ecb6b71",
    TABLES / "recordings.csv": "acf62462b8b7d29af8aee4cb3b6e4c10a4f97128b751c9905ab2f264ab484866",
    TABLES / "overlaps.csv": "dbf549a5840239695b7d849f2c6d29e10b854425e2d20aeac32082df81de78f9",
    TABLES / "suspect_intervals.csv": "cf920f2135a06dce0e101506d9bc1e738b779c6436e0ea8674c249c70ce1de8a",
    REFERENCE / "matched_windows.csv": "4b7bc61d74503408405f4aa4e2a77483e0498ba07f9ea7eebbecc6eb7d00e209",
    REFERENCE
    / "participant_predictions.csv": "e94b8a3ad82bd4b5e072f7e60cba44f72d77fc9eaa182f0b541158b9eae33e5c",
    PACKED: "49a19e42f47e6667f1ab2530d14e2af9fa0a805660e5d0dbafb30cc85f9f2e8e",
}


def validate_arm(data, folds, overlaps, arm):
    _, nr, npht = ARMS[arm]
    check(data.dataset.value_counts().to_dict() == {REST: nr, PHOTO: npht}, arm + " counts")
    check(not data.isna().any().any() and data.index.is_unique, arm + " missing or duplicate rows")
    check(data.test_fold.eq(data.subject.map(folds.test_fold)).all(), arm + " changed folds")
    check(
        (data.support_start >= 0).all()
        and (data.start_sample - data.support_start == PAD).all()
        and (data.end_sample - data.start_sample == SAMPLES).all()
        and (data.support_end - data.end_sample == PAD).all(),
        arm + " invalid support",
    )
    for ds in (REST, PHOTO):
        sub = data[data.dataset == ds]
        check(set(sub.subject) == set(folds.index), arm + " participant mismatch")
        check(sub.nominal_hz.isin([0] if ds == REST else [5, 10, 15, 20]).all(), arm + " rate")
        for sid, g in sub.groupby("subject"):
            g = g.sort_values("support_start")
            check(not (g.support_start < g.support_end.shift()).any(), sid + " reused raw input")
            ov = overlaps.loc[sid]
            if ds == PHOTO and ov.classification == "candidate_only":
                continue
            prefix, margin = ("closed", GUARD) if ds == REST else ("photo", 0)
            a, b = [round(ov[prefix + "_" + edge + "_seconds"] * FS) for edge in ("start", "end")]
            check(
                not ((g.support_start < b + margin) & (g.support_end > a - margin)).any(),
                sid + " shared origin",
            )


def load_data():
    for path, digest in PINNED.items():
        check(
            sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest,
            "Changed input " + str(path),
        )
    folds = pd.read_csv(TABLES / "participant_folds.csv").set_index("subject")
    check(
        len(folds) == 73 and folds.index.is_unique and set(folds.test_fold) == set(range(1, 6)),
        "Original folds required",
    )
    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    frames = {}
    for arm, (name, _, _) in ARMS.items():
        data = pd.read_csv(TABLES / name)
        validate_arm(data, folds, overlaps, arm)
        frames[arm] = data
    # Cache IDs are shared only for identical raw support. Each run has its own selection.
    union = pd.concat(frames.values()).drop_duplicates().sort_values(INDEX).reset_index(drop=True)
    check(not union.duplicated(INDEX).any(), "Inconsistent shared rows")
    ids = union.set_index(INDEX).index
    union["diagnosis"] = union.subject.map(folds.diagnosis)
    for arm, frame in frames.items():
        frames[arm] = union.loc[ids.get_indexer(frame.set_index(INDEX).index)].copy()
    strict_rest = frames["strict"].query("dataset==@REST")
    check(set(strict_rest.index) <= set(frames["standard"].index), "Unexpected rest selection")
    original = pd.read_csv(REFERENCE / "matched_windows.csv")
    selected = []
    retained = 0
    for sid, g in strict_rest.groupby("subject"):
        wanted = original[original.subject == sid].start_sample
        keep = g[g.support_start.isin(wanted)].index
        retained += len(keep)
        rng = np.random.default_rng([SEED, int(sid[-3:])])
        selected.extend(keep)
        selected.extend(rng.choice(g.index.difference(keep), size=len(wanted) - len(keep), replace=False))
    matched = union.loc[selected]
    check(
        retained == 208
        and len(matched) == 221
        and matched.index.is_unique
        and matched.subject.nunique() == 73,
        "Unexpected matched resting sample",
    )
    return frames, union, matched


def build_cache(rows, strict_ids, path):
    hashes = verify_raw(rows)
    check(len(hashes) == 219, "Unexpected raw EEG inventory")
    inventory = (
        pd.read_csv(TABLES / "recordings.csv").query("source=='raw'").set_index(["subject", "dataset"])
    )
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("source=='raw'")
    expected = pd.read_csv(TABLES / "input_integrity.csv").set_index("path").sha256_after
    cache = np.memmap(path, dtype="float32", mode="w+", shape=(len(rows), 19, SAMPLES))
    try:
        for (sid, ds), part in rows.groupby(["subject", "dataset"]):
            rec = inventory.loc[sid, ds]
            raw_path, x, names = read_signal(rec)
            check(names == CHANNELS and part.diagnosis.eq(rec.diagnosis).all(), sid + " raw metadata")
            bad = np.zeros(x.shape[1], dtype=bool)
            for f in flags[(flags.subject == sid) & (flags.dataset == ds)].itertuples():
                bad[f.start_sample : f.end_sample] = True
            if ds == PHOTO:
                e = rec.path.replace("_eeg.set", "_events.tsv")
                hashes[e] = checksum(ROOT / "data" / e)
                check(hashes[e] == expected.loc[e], sid + " changed events")
                events, blocks = intervals(raw_path, x.shape[1], sid)
                bad |= event_mask(events, len(bad), NOTES, FS // 2)
                opened = [b for b in blocks if b["explicit"] and b["eye_state"] == "open eyes"]
            for r in part.itertuples():
                a, b = r.support_start, r.support_end
                if ds == PHOTO:
                    check(
                        any(
                            t["hz"] == r.nominal_hz and t["start_sample"] <= a and b <= t["end_sample"]
                            for t in opened
                        ),
                        sid + " invalid strobe or eye state",
                    )
                raw = x[:, a:b]
                check(
                    raw.shape == (19, 1000) and not bad[a:b].any() and np.abs(raw).max() < 6300,
                    sid + " raw QC",
                )
                if r.Index in strict_ids:
                    check(np.ptp(raw, axis=1).max() <= 500, sid + " strict raw range")
                y = clean_window(raw)
                check(y.shape == (19, SAMPLES) and tests(y)[0], sid + " local filter QC")
                cache[r.Index] = (y - y.mean(0)) / 20.0
        cache.flush()
        check(len(hashes) == 292, "Missing event checksums")
        return cache, hashes
    except BaseException:
        close_memmap(cache)
        raise


def split(data, matched, outer, inner=None):
    training = data[~data.test_fold.isin([outer, inner])]
    src = training[training.dataset == REST]
    tgt = training[training.dataset == PHOTO].drop(columns="diagnosis")
    val = None if inner is None else matched[matched.test_fold == inner]
    train = set(src.subject)
    validation = set() if val is None else set(val.subject)
    test = set(data[data.test_fold == outer].subject)
    check(
        train == set(tgt.subject)
        and not (train & test or train & validation or validation & test)
        and len(train | validation | test) == 73
        and len(test) > 0,
        "Subject leakage",
    )
    check(
        set(src.diagnosis) == set(CLASSES)
        and (
            val is None
            or (
                set(val.diagnosis) == set(CLASSES)
                and val.dataset.eq(REST).all()
                and set(val.index) <= set(data.index)
            )
        ),
        "Invalid resting validation",
    )
    return src, tgt, val


class FoldCache:
    """Deny access to outer-test, other-arm and validation-photic windows during fitting."""

    def __init__(self, cache, source, target, validation):
        self.shape = cache.shape
        self.cache = cache
        self.allowed = np.zeros(len(cache), dtype=bool)
        for rows in (source, target, validation):
            if rows is not None:
                self.allowed[rows.index] = True

    def __getitem__(self, ids):
        check(self.allowed[ids].all(), "Attempted held-out cache access")
        return self.cache[ids]


def fit(cache, parts, device, seed, epochs, smoke):
    source, target, val = parts
    labels = np.full(len(cache), -1, dtype=np.int64)
    labels[source.index] = pd.Categorical(source.diagnosis, categories=CLASSES).codes
    check((labels[source.index] >= 0).all() and (labels[target.index] == -1).all(), "Invalid source labels")
    return fit_emg_fold(
        torch,
        FoldCache(cache, *parts),
        source,
        target,
        val,
        labels,
        build_lateral_profile(torch, CHANNELS, device),
        epochs,
        device,
        seed,
        teacher_epochs=1 if smoke else 8,
        lr=5e-4,
        emg_cons_weight=0.5,
    )


def train_arm(data, matched, cache, out, device, smoke, *, fit_fn=fit, max_epochs=MAX_EPOCHS):
    out.mkdir()
    epochs, seeds = (1, 1) if smoke else (max_epochs, 3)
    predictions, windows, history, details = [], [], [], []
    start = time.perf_counter()
    for outer in ([1] if smoke else range(1, 6)):
        scores = []
        for inner in sorted(set(range(1, 6)) - {outer}):
            seed = SEED + 10 * outer + inner
            _, hist = fit_fn(cache, split(data, matched, outer, inner), device, seed, epochs, smoke)
            check(
                len(hist) == epochs and np.isfinite(pd.DataFrame(hist).to_numpy()).all(),
                "Incomplete or nonfinite validation history",
            )
            scores.append([r["balanced_accuracy"] for r in hist])
            history.extend(dict(outer=outer, inner=inner, seed=seed, **r) for r in hist)
            if smoke:
                break
        check(np.isfinite(scores).all(), "Nonfinite validation scores")
        chosen = int(smooth_scores(scores).argmax()) + 1
        models = []
        refit_seeds = [SEED + 100 * outer + i for i in range(seeds)]
        for seed in refit_seeds:
            model, _ = fit_fn(cache, split(data, matched, outer), device, seed, chosen, smoke)
            models.append(model)
        torch.save({f"seed_{i}": m.state_dict() for i, m in enumerate(models)}, out / f"fold_{outer}.pt")
        test = data[data.test_fold == outer]
        for name, g in (
            ("eyes_closed", test[test.dataset == REST]),
            ("eyes_closed_matched", matched[matched.test_fold == outer]),
            ("photic", test[test.dataset == PHOTO]),
        ):
            pred, w = predict_models(torch, models, cache, g, device)
            check(np.isfinite(w[CLASSES]).all().all(), "Nonfinite held-out probabilities")
            predictions.append(pred.assign(condition=name))
            if name == "photic":
                w = w.join(g[["nominal_hz", "start_sample", "end_sample", "support_start", "support_end"]])
                windows.append(w)
                predictions.append(
                    aggregate_windows(w, equal_rate=True).assign(condition="photic_equal_rate")
                )
        details.append(dict(outer=outer, epochs=chosen, seeds=refit_seeds))
        print(f"{out.name} fold {outer} complete, {chosen} refit epoch(s)", flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    metrics = []
    for name, part in pred.groupby("condition"):
        check(
            part.subject.is_unique
            and len(part) == (data[data.test_fold == 1].subject.nunique() if smoke else 73),
            "Incomplete out-of-fold predictions",
        )
        recall = recalls(part)
        metrics.append(
            dict(
                condition=name,
                participants=len(part),
                balanced_accuracy=recall.mean(),
                **{"recall_" + c: recall[c] for c in CLASSES},
            )
        )
    pred.to_csv(out / "participant_predictions.csv", index=False)
    pd.concat(windows).to_csv(out / "photic_windows.csv", index=False)
    pd.DataFrame(history).to_csv(out / "validation_history.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)
    record = dict(
        arm=out.name,
        folds=details,
        windows=data.dataset.value_counts().to_dict(),
        parameters=sum(p.numel() for p in models[0].parameters()),
        seconds=time.perf_counter() - start,
    )
    (out / "run.json").write_text(json.dumps(record, indent=2))
    return pred


def comparisons(out, predictions, smoke):
    reference = pd.read_csv(REFERENCE / "participant_predictions.csv")
    if smoke:
        reference = reference[reference.test_fold == 1]
    else:
        eq = reference[reference.condition == "photic_equal_rate"]
        check(np.isclose(recalls(eq).mean(), 0.6349206349206349), "Unexpected reference run")
    packed = pd.read_csv(PACKED)
    rates = packed[packed.nominal_hz.isin([10, 15])].groupby("subject").nominal_hz.nunique()
    both = set(rates[rates == 2].index) & set(reference.subject)
    check(smoke or len(both) == 60, "Changed reference subgroup")
    summaries = {}
    transitions = []
    all_preds = {"original": reference, **predictions}
    for left, right in (("strict", "original"), ("standard", "original"), ("strict", "standard")):
        for group in ("all", "original_both_rates"):

            def select(name):
                df = all_preds[name]
                part = df[df.condition.eq("photic_equal_rate")]
                return part if group == "all" else part[part.subject.isin(both)]

            a, b = select(left), select(right)
            joined = a[KEY + ["prediction"]].merge(
                b[KEY + ["prediction"]], on=KEY, validate="1:1", suffixes=("_new", "_base")
            )
            check(
                len(joined) == len(a) == len(b) and set(a.diagnosis) == set(CLASSES), "Unpaired comparison"
            )
            tag = f"{left}_minus_{right}_{group}"
            if group == "all":
                transitions.append(joined.assign(comparison=tag))
            delta = paired_bootstrap_delta(a, b)
            delta.update(
                new_balanced_accuracy=recalls(a).mean(),
                base_balanced_accuracy=recalls(b).mean(),
                recall_changes=(recalls(a) - recalls(b)).to_dict(),
            )
            summaries[tag] = delta
            if not smoke and group == "all":
                print(
                    f"{tag}: {100*delta['balanced_accuracy_gain']:+.2f} pp, "
                    f"{delta['corrected']} corrected, {delta['newly_incorrect']} newly incorrect"
                )
    pd.concat(transitions).to_csv(out / "participant_changes.csv", index=False)
    (out / "comparisons.json").write_text(json.dumps(summaries, indent=2))


def run_recovery(*, description, directory, fit_fn, max_epochs, compare, metadata, scripts=()):
    parser = argparse.ArgumentParser(description=description)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verify-data", action="store_true")
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--train", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    start = time.perf_counter()
    device = torch.device(args.device)
    if not args.verify_data and device.type == "cuda":
        check(torch.cuda.is_available(), "CUDA unavailable")
    frames, rows, matched = load_data()
    log = []
    for arm, data in frames.items():
        for outer in range(1, 6):
            for inner in [None, *sorted(set(range(1, 6)) - {outer})]:
                src, tgt, val = split(data, matched, outer, inner)
                for role, part in (
                    ("rest_fit", src),
                    ("photic_adapt", tgt),
                    ("rest_validate", val),
                    ("test", data[data.test_fold == outer]),
                ):
                    if part is not None:
                        log.append(
                            dict(
                                arm=arm,
                                outer=outer,
                                inner=inner or 0,
                                role=role,
                                subjects="|".join(sorted(part.subject.unique())),
                                windows=len(part),
                            )
                        )
        print(
            f"{arm}: 73 participants, 20 inner splits, 5 refits, {len(data[data.dataset==PHOTO])} photic windows",
            flush=True,
        )
    target = OUTPUTS / directory
    target.mkdir(parents=True, exist_ok=True)
    mode = "smoke" if args.smoke else "full"
    with tempfile.TemporaryDirectory(dir=target) as temp:
        cache, hashes = build_cache(rows, set(frames["strict"].index), Path(temp) / "windows.bin")
        try:
            print(
                f"Verified {len(hashes)} EEG and event files, {len(rows)} unique supports, 221 common resting controls.",
                flush=True,
            )
            if args.verify_data:
                return
            out = target / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + mode)
            out.mkdir()
            print(out, flush=True)
            matched.to_csv(out / "matched_windows.csv", index=False)
            pd.DataFrame(log).to_csv(out / "split_audit.csv", index=False)
            predictions = {}
            for arm, data in frames.items():
                predictions[arm] = train_arm(
                    data,
                    matched,
                    cache,
                    out / arm,
                    device,
                    args.smoke,
                    fit_fn=fit_fn,
                    max_epochs=max_epochs,
                )
            compare(out, predictions, args.smoke)
            files = [
                "train_recovery_emg",
                "audit_photic_recovery",
                "audit_photic_coverage",
                "eeg_signal",
                "train_source_cnn",
                "train_spectral_cdan",
                "train_bandpower_baseline",
                "run_emg_robust_distillation",
                "evaluate_equal_rate_photic",
                "evaluate_frozen_photic",
                *scripts,
            ]
            record = dict(
                mode=mode,
                **metadata(args.smoke),
                seed=SEED,
                epoch_selection="smoothed inner balanced accuracy on common resting controls",
                max_epochs=1 if args.smoke else max_epochs,
                learning_rate=0.0005,
                weight_decay=0.02,
                batch=BATCH,
                classes=CLASSES.tolist(),
                channels=CHANNELS,
                fs=FS,
                samples=SAMPLES,
                context_per_side=PAD,
                filter_taps=TAPS.tolist(),
                preprocessing="valid FIR, linear detrending, CAR / 20 uV",
                python=platform.python_version(),
                numpy=np.__version__,
                pandas=pd.__version__,
                scipy=scipy.__version__,
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                commit=subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
                ).stdout.strip(),
                script_sha256={name: checksum(ROOT / "scripts" / (name + ".py")) for name in files},
                inputs_lf_sha256={p.relative_to(ROOT).as_posix(): h for p, h in PINNED.items()},
                raw_sha256=hashes,
                bootstrap_replicates=20000,
                bootstrap_seed=42,
                seconds=time.perf_counter() - start,
            )
            (out / "run.json").write_text(json.dumps(record, indent=2))
            print("Completed", out, flush=True)
        finally:
            close_memmap(cache)


def emg_metadata(smoke):
    return dict(
        primary="strict vs original, photic_equal_rate, 73 participants",
        sensitivity="standard vs original and strict vs standard",
        reference=REFERENCE.relative_to(ROOT).as_posix(),
        reference_epochs=1 if smoke else 8,
        reference_seed_offset=50000,
        consistency=0.5,
        samples_per_person=PER_PERSON,
        spectral_bands=BAND_EDGES_HZ,
    )


def main():
    run_recovery(
        description=__doc__,
        directory="recovery_emg_1600ms",
        fit_fn=fit,
        max_epochs=MAX_EPOCHS,
        compare=comparisons,
        metadata=emg_metadata,
    )


if __name__ == "__main__":
    main()
