"""Controlled Source CNN, DANN and CDAN rerun after masking all 13 candidate-only overlap regions."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from evaluate_reverse_transfer import inventory, require
from train_controlled_da import ARMS, EPOCHS, FOLDS, SEEDS, evaluate, train
from train_source_cnn import (
    BATCH, CLASSES, OUTPUTS, PER_PERSON, PHOTO, REST, ROOT, TABLES,
    checksum, class_weights, verify_raw,
)
from train_spectral_cdan import close_memmap
from eeg_signal import GUARD, prepare_signal, read_signal

ORIG_DIR = OUTPUTS / "controlled_da" / "20261218T114424864886Z_full"
BOOT_RESAMPLES = 100000
BOOT_SEED = 20261218


def exact_swap_69(diff, w):
    """Exact two-sided paired sign-flip p-value via DP convolution on the integer score grid."""
    counts = [int(round(1.0 / (3.0 * w[i]))) for i in range(len(w))]
    scale = 15 * int(np.lcm.reduce(sorted(set(counts))))
    raw = diff * w * scale
    steps = np.rint(raw).astype(int)
    np.testing.assert_allclose(raw, steps, atol=1e-9)
    observed = abs(int(steps.sum()))
    if observed == 0:
        return 1.0
    pmf = np.ones(1, dtype=np.float64)
    for k in np.abs(steps[steps != 0]):
        updated = np.zeros(len(pmf) + 2 * int(k), dtype=np.float64)
        updated[:-2 * int(k)] += pmf * 0.5
        updated[2 * int(k):] += pmf * 0.5
        pmf = updated
    require(np.isclose(pmf.sum(), 1.0), "Sign distribution does not sum to 1")
    return float(pmf[np.abs(np.arange(len(pmf)) - len(pmf) // 2) >= observed].sum())


def build_cache_masked(data, path, guard=GUARD):
    """Build float32 window memmap masking confirmed AND candidate_only overlap spans before filtering."""
    records = pd.read_csv(TABLES / "recordings.csv").query("source=='raw'").set_index(["subject", "dataset"])
    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("source=='raw'")
    cache = np.memmap(path, mode="w+", dtype="float32", shape=(len(data), 19, 1000))
    order = None
    for (sid, ds), group in data.groupby(["subject", "dataset"]):
        _, raw, names = read_signal(records.loc[(sid, ds)])
        if order is not None and names != order:
            raise ValueError(f"Channel order changed for {sid} {ds}")
        order = names
        overlap = overlaps.loc[sid].copy()
        suspect = flags[(flags.subject == sid) & (flags.dataset == ds)]
        _, _, _, signal = prepare_signal(raw, overlap, suspect, ds == PHOTO, guard=guard)
        for row in group.itertuples():
            y = signal[:, row.start_sample:row.end_sample]
            if y.shape != (19, 1000) or not np.isfinite(y).all():
                raise ValueError(f"Invalid masked window {row}")
            cache[row.Index] = (y - y.mean(axis=0)) / 20.0
    cache.flush()
    return cache, order


def overlap_excluded_inventory():
    """Apply confirmed + all 13 candidate_only overlap masks (with 7 s guard) to the controlled inventory."""
    data, people, _ = inventory()
    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    records = pd.read_csv(TABLES / "recordings.csv").query("source=='raw'").set_index(["subject", "dataset"])
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("source=='raw'")

    cand_all = sorted(overlaps.index[overlaps.classification == "candidate_only"].tolist())
    require(len(cand_all) == 13, f"Expected 13 candidate_only rows, got {len(cand_all)}")
    cand_in_73 = sorted(set(cand_all) & set(people.subject))

    drop_guarded = []
    drop_unguarded = []
    for sid in cand_in_73:
        ov = overlaps.loc[sid].copy()
        for ds in (REST, PHOTO):
            grp = data[(data.subject == sid) & (data.dataset == ds)]
            if grp.empty:
                continue
            _, raw, _ = read_signal(records.loc[(sid, ds)])
            sus = flags[(flags.subject == sid) & (flags.dataset == ds)]
            _, _, _, sig_g = prepare_signal(raw, ov, sus, ds == PHOTO, guard=GUARD)
            prefix = "photo" if ds == PHOTO else "closed"
            s_a = round(ov[f"{prefix}_start_seconds"] * 500)
            s_b = round(ov[f"{prefix}_end_seconds"] * 500)
            for row in grp.itertuples():
                y = sig_g[:, row.start_sample:row.end_sample]
                if y.shape != (19, 1000) or not np.isfinite(y).all():
                    drop_guarded.append(row.Index)
                if row.end_sample > s_a and row.start_sample < s_b:
                    drop_unguarded.append(row.Index)

    drop_guarded = sorted(set(drop_guarded))
    drop_unguarded = sorted(set(drop_unguarded))
    removed_rest_g = int((data.loc[drop_guarded, "dataset"] == REST).sum())
    removed_photo_g = int((data.loc[drop_guarded, "dataset"] == PHOTO).sum())
    removed_rest_u = int((data.loc[drop_unguarded, "dataset"] == REST).sum())
    removed_photo_u = int((data.loc[drop_unguarded, "dataset"] == PHOTO).sum())

    kept = data.drop(index=drop_guarded).copy()
    survivors = sorted(set(kept.loc[kept.dataset == PHOTO, "subject"]))
    dropped_subs = sorted(set(people.subject) - set(survivors))
    kept = kept[kept.subject.isin(survivors)].reset_index(drop=True)
    people_kept = people[people.subject.isin(survivors)].sort_values("subject").reset_index(drop=True)

    # Preserve original matched resting windows where possible; trim excess deterministically (seed 42).
    rng = np.random.default_rng(42)
    trimmed = {}
    for sid in survivors:
        n_ph = int(((kept.subject == sid) & (kept.dataset == PHOTO)).sum())
        m_idx = kept.index[(kept.subject == sid) & (kept.dataset == REST) & kept.matched].to_numpy()
        if len(m_idx) > n_ph:
            drop_m = rng.choice(m_idx, size=len(m_idx) - n_ph, replace=False)
            kept.loc[drop_m, "matched"] = False
            trimmed[sid] = (int(len(m_idx)), n_ph)
        elif len(m_idx) < n_ph:
            avail = kept.index[(kept.subject == sid) & (kept.dataset == REST) & (~kept.matched)].to_numpy()
            add_m = rng.choice(avail, size=n_ph - len(m_idx), replace=False)
            kept.loc[add_m, "matched"] = True
            trimmed[sid] = (int(len(m_idx)), n_ph)

    n_rest = int((kept.dataset == REST).sum())
    n_photo = int((kept.dataset == PHOTO).sum())
    n_match = int(((kept.dataset == REST) & kept.matched).sum())
    require(n_match == n_photo, f"Matched count {n_match} != photic count {n_photo}")
    require(set(kept.subject) == set(people_kept.subject), "Subject mismatch after trimming")

    audit_info = dict(
        candidate_only_total=len(cand_all),
        candidate_only_in_73=cand_in_73,
        removed_rest_unguarded=removed_rest_u,
        removed_photic_unguarded=removed_photo_u,
        removed_rest_guarded=removed_rest_g,
        removed_photic_guarded=removed_photo_g,
        dropped_participants={
            s: int(((data.subject == s) & (data.dataset == PHOTO)).sum()) for s in dropped_subs
        },
        retained_participants=len(survivors),
        retained_diagnosis_counts=people_kept.diagnosis.value_counts().reindex(CLASSES).to_dict(),
        retained_rest_windows=n_rest,
        retained_photic_windows=n_photo,
        retained_matched_rest_windows=n_match,
        retained_photic_by_hz={
            int(k): int(v) for k, v in kept[kept.dataset == PHOTO].nominal_hz.value_counts().sort_index().items()
        },
        rematched_participants={k: {"before": a, "after": b} for k, (a, b) in trimmed.items()},
    )
    return kept, people_kept, audit_info


def split_subset(data, fold, expected_n):
    require(data.index.equals(pd.RangeIndex(len(data))), "Cache index mismatch")
    fit = data[data.test_fold != fold]
    test = data[data.test_fold == fold]
    src = fit.loc[fit.dataset == REST, ["subject", "diagnosis"]]
    tgt = fit.loc[fit.dataset == PHOTO, ["subject"]]
    require(set(src.subject) == set(tgt.subject) == set(fit.subject), "Unpaired training")
    require(set(fit.subject).isdisjoint(test.subject), "Held-out participant in training")
    require(len(set(fit.subject) | set(test.subject)) == expected_n, "Unexpected cohort size")
    require(set(src.diagnosis) == set(CLASSES), "Missing source class")
    return src, tgt, test


def compute_metrics(pred, expected_n, smoke):
    keys = ["arm", "condition", "seed"]
    rows = []
    for key, g in pred.groupby(keys):
        require(g.subject.is_unique and (smoke or len(g) == expected_n), f"Invalid coverage for {key}")
        row = dict(zip(keys, key))
        row["accuracy"] = (g.prediction == g.diagnosis).mean()
        row["participants"] = len(g)
        for c in CLASSES:
            actual, guessed = g.diagnosis == c, g.prediction == c
            tp = int((actual & guessed).sum())
            row["precision_" + c] = tp / max(1, int(guessed.sum()))
            row["recall_" + c] = tp / int(actual.sum())
            row["f1_" + c] = 2 * tp / max(1, int(actual.sum() + guessed.sum()))
        for metric in ("precision", "recall", "f1"):
            row["macro_" + metric] = float(np.mean([row[metric + "_" + c] for c in CLASSES]))
        row["balanced_accuracy"] = row["macro_recall"]
        rows.append(row)
    return pd.DataFrame(rows)


def compare_with_original(pred_excl, people_69, out):
    """Compare Excl.(69) against Orig.(73) and Orig.(69) with paired bootstrap CI and exact DP p-value."""
    orig_pred = pd.read_csv(ORIG_DIR / "participant_predictions.csv")
    surv_ids = people_69.subject.tolist()
    labels = people_69.set_index("subject").loc[surv_ids, "diagnosis"].to_numpy()
    folds = people_69.set_index("subject").loc[surv_ids, "test_fold"].to_numpy()
    w = sum((labels == c) / (3.0 * np.sum(labels == c)) for c in CLASSES)

    rng = np.random.default_rng(BOOT_SEED)
    W = np.zeros((BOOT_RESAMPLES, len(surv_ids)), dtype=np.float64)
    for c in CLASSES:
        idx = np.flatnonzero(labels == c)
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), BOOT_RESAMPLES) / (3.0 * len(idx))

    def cube_photic(frame, arm, ids):
        sub = frame[(frame.arm == arm) & (frame.condition == "photic_equal_rate")]
        wide = sub.assign(ok=(sub.prediction == sub.diagnosis).astype(float)).pivot(
            index="seed", columns="subject", values="ok"
        )
        return wide.loc[list(SEEDS), ids].to_numpy()

    roster73 = pd.read_csv(ORIG_DIR / "participant_folds.csv").sort_values("subject")
    ids73 = roster73.subject.tolist()
    labels73 = roster73.diagnosis.to_numpy()
    w73 = sum((labels73 == c) / (3.0 * np.sum(labels73 == c)) for c in CLASSES)

    rows = []
    orig69_cubes = {}
    excl69_cubes = {}
    for arm in ARMS:
        c73 = cube_photic(orig_pred, arm, ids73)
        c69_o = cube_photic(orig_pred, arm, surv_ids)
        c69_e = cube_photic(pred_excl, arm, surv_ids)
        orig69_cubes[arm] = c69_o
        excl69_cubes[arm] = c69_e

        s73 = c73 @ w73
        s69_o = c69_o @ w
        s69_e = c69_e @ w
        diff = c69_e.mean(0) - c69_o.mean(0)
        boot = W @ diff
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p_dp = exact_swap_69(diff, w)
        rows.append(dict(
            comparison=f"{arm}: Excl(69) vs Orig(69)",
            orig_73_mean=float(s73.mean() * 100),
            orig_73_sd=float(s73.std(ddof=1) * 100),
            orig_69_mean=float(s69_o.mean() * 100),
            orig_69_sd=float(s69_o.std(ddof=1) * 100),
            excl_69_mean=float(s69_e.mean() * 100),
            excl_69_sd=float(s69_e.std(ddof=1) * 100),
            delta_73_pp=float((s69_e.mean() - s73.mean()) * 100),
            delta_69_pp=float((s69_e.mean() - s69_o.mean()) * 100),
            ci95_low_pp=float(lo * 100),
            ci95_high_pp=float(hi * 100),
            p_exact_dp=p_dp,
        ))

    for arm, ref in [("dann", "source_only"), ("cdan", "source_only"), ("cdan", "dann")]:
        diff = excl69_cubes[arm].mean(0) - excl69_cubes[ref].mean(0)
        delta = float((diff @ w) * 100)
        boot = W @ diff
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p_dp = exact_swap_69(diff, w)
        omit = []
        for f in FOLDS:
            keep = folds != f
            wf = sum((keep & (labels == c)) / (3.0 * np.sum(keep & (labels == c))) for c in CLASSES)
            omit.append(float((diff @ wf) * 100))
        rows.append(dict(
            comparison=f"Excl(69): {arm} vs {ref}",
            orig_73_mean=np.nan, orig_73_sd=np.nan,
            orig_69_mean=np.nan, orig_69_sd=np.nan,
            excl_69_mean=float((excl69_cubes[arm] @ w).mean() * 100),
            excl_69_sd=float((excl69_cubes[arm] @ w).std(ddof=1) * 100),
            delta_73_pp=np.nan,
            delta_69_pp=delta,
            ci95_low_pp=float(lo * 100),
            ci95_high_pp=float(hi * 100),
            p_exact_dp=p_dp,
            omit_fold_min_pp=min(omit),
            omit_fold_max_pp=max(omit),
        ))

    # Also record dropped participants' baseline outcomes across all 15 decisions
    dropped_ids = sorted(set(ids73) - set(surv_ids))
    d_sub = orig_pred[(orig_pred.condition == "photic_equal_rate") & (orig_pred.subject.isin(dropped_ids))]
    dropped_summary = {}
    for sid in dropped_ids:
        g = d_sub[d_sub.subject == sid]
        dropped_summary[sid] = dict(
            diagnosis=str(g.diagnosis.iloc[0]),
            correct=int((g.prediction == g.diagnosis).sum()),
            total=int(len(g)),
        )

    df = pd.DataFrame(rows)
    df.to_csv(out / "comparison_vs_orig.csv", index=False)
    (out / "dropped_participants_baseline.json").write_text(json.dumps(dropped_summary, indent=2))
    print("\n=== Comparison vs Original ===")
    print(df.round(3).to_string())
    print("Dropped baseline correctness (out of 15):", dropped_summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train", action="store_true")
    group.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    data, people, audit_info = overlap_excluded_inventory()
    expected_n = len(people)
    split_rows = []
    for fold in FOLDS:
        src, tgt, test = split_subset(data, fold, expected_n)
        for sid in people.subject:
            is_tr = sid in set(src.subject)
            require(is_tr == (sid in set(tgt.subject)) and is_tr != (sid in set(test.subject)), "Leakage")
            split_rows.append(dict(fold=fold, subject=sid, source_train=is_tr, target_train=is_tr, held_out=not is_tr))
    print(json.dumps(audit_info, indent=2))
    if not (args.train or args.smoke):
        return

    device = torch.device(args.device)
    require(args.device == "cpu" or torch.cuda.is_available(), "CUDA unavailable")
    seeds = SEEDS[:1] if args.smoke else SEEDS
    epochs = 1 if args.smoke else EPOCHS
    folds = [1] if args.smoke else list(FOLDS)
    tag = "smoke" if args.smoke else "full"
    out = OUTPUTS / "controlled_da_overlap_excluded" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_") + tag)
    out.mkdir(parents=True)
    print(out, flush=True)

    raw = verify_raw(data)
    data.to_csv(out / "windows.csv", index=False)
    people.to_csv(out / "participant_folds.csv", index=False)
    pd.DataFrame(split_rows).to_csv(out / "split_audit.csv", index=False)
    (out / "exclusion_audit.json").write_text(json.dumps(audit_info, indent=2))
    config = dict(
        status="running", mode=tag, reference=ORIG_DIR.name,
        arms=list(ARMS), seeds=list(seeds), folds=folds, epochs=epochs,
        device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        torch=torch.__version__, python=__import__("platform").python_version(),
        raw=raw, script=checksum(Path(__file__)),
        batch=BATCH, draws_per_person=PER_PERSON, domain_weight=0.5,
        lr=0.0005, weight_decay=0.02, label_smoothing=0.05, guard_samples=GUARD,
        mask_candidate_only=True,
    )
    manifest = out / "run.json"
    manifest.write_text(json.dumps(config, indent=2))

    path = out / "windows.bin"
    cache, channels = build_cache_masked(data, path)
    predictions, histories = [], []
    try:
        for fold in folds:
            src, tgt, test = split_subset(data, fold, expected_n)
            for seed in seeds:
                for arm in ARMS:
                    start = time.perf_counter()
                    init = seed * 10 + fold
                    model, history = train(cache, src, None if arm == "source_only" else tgt, arm, init, epochs, device)
                    name = f"{arm}_fold{fold}_seed{seed}"
                    torch.save(model.state_dict(), out / (name + ".pt"))
                    fields = dict(arm=arm, seed=seed, fold=fold, initialization=init)
                    histories.extend(dict(**fields, **h) for h in history)
                    predictions.append(evaluate(model, cache, test, device).assign(**fields))
                    print(f"{name} complete in {time.perf_counter()-start:.1f}s", flush=True)
                    del model
    finally:
        close_memmap(cache)
        if path.exists():
            path.unlink()

    pred_all = pd.concat(predictions, ignore_index=True)
    pd.DataFrame(histories).to_csv(out / "history.csv", index=False)
    pred_all.to_csv(out / "participant_predictions.csv", index=False)
    metrics = compute_metrics(pred_all, expected_n, args.smoke)
    metrics.to_csv(out / "metrics.csv", index=False)
    summary = metrics.drop(columns=["seed", "participants"]).groupby(["arm", "condition"]).agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(out / "summary.csv")
    print("\n=== Summary ===")
    print((summary[["balanced_accuracy_mean", "balanced_accuracy_std", "macro_f1_mean", "recall_AD_mean", "recall_FTD_mean", "recall_HC_mean"]] * 100).round(2).to_string())

    if not args.smoke:
        compare_with_original(pred_all, people, out)

    manifest.write_text(json.dumps(dict(config, status="complete", channels=list(channels)), indent=2))
    print("Completed", out, flush=True)


if __name__ == "__main__":
    main()
