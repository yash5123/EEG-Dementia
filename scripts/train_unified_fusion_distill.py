"""Unified harmonic-notched connectivity-spectral-temporal network with extra87 hybrid teacher and rate-balanced distillation."""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import periodogram
from scipy.special import logsumexp, softmax

from check_window_stability import omissions
from eeg_signal import FS, GUARD
from evaluate_equal_rate_photic import KEY, aggregate_windows, compute_stability, paired_bootstrap_delta
from train_bandpower_baseline import BANDS, CLASSES, FILES, OUTPUTS, PHOTO, REST, ROOT, checksum, inputs, verify_raw
from train_connectivity_cdan import (
    MAX_EPOCHS, TGT_PER_PERSON, augment_domain_eeg, make_connectivity_cdan_model,
)
from train_dann import adaptation_rows
from train_source_cnn import BATCH, SEED, build_cache, class_weights, matched_rest, recalls
from train_spectral_cdan import (
    N_TIME, close_memmap, coral_loss, entropy_vec, extra_resting_rows,
    predict_models, sample_per_person, smooth_scores,
)

CLASS_LIST = CLASSES.tolist()


def load_packed_photic(manifest_path, paired_people):
    """Load audited packed photic candidates restricted cleanly to the 73-subject fold cohort."""
    raw = pd.read_csv(manifest_path)
    packed = raw.merge(paired_people, on="subject", validate="many_to_one").sort_values(
        ["subject", "start_sample"]
    ).reset_index(drop=True)
    for _, group in packed.groupby("subject"):
        if (group["start_sample"].to_numpy()[1:] < group["end_sample"].to_numpy()[:-1]).any():
            raise ValueError(f"Overlapping packed photic windows in {manifest_path}")
    if set(packed["subject"]) != set(paired_people["subject"]):
        raise ValueError("Missing paired participant in packed photic manifest")
    if not (packed["end_sample"] - packed["start_sample"]).eq(N_TIME).all():
        raise ValueError("Expected two-second photic windows")
    if not packed["nominal_hz"].isin([5, 10, 15, 20]).all():
        raise ValueError("Unsupported nominal stimulation frequency")
    return packed.assign(dataset=PHOTO)


def compute_rest_bandpower_features(cache, rest_indices):
    """Compute 95-dim channel-wise 5-band log power directly from verified cache windows."""
    feats = np.empty((len(rest_indices), 19 * len(BANDS)), dtype=np.float64)
    for start in range(0, len(rest_indices), 128):
        batch_ids = rest_indices[start:start + 128]
        arr = np.asarray(cache[batch_ids], dtype=np.float64) * 20.0
        freqs, psd = periodogram(arr, fs=FS, window="hann", axis=-1)
        df = freqs[1] - freqs[0]
        pows = [
            psd[..., (freqs >= lo) & ((freqs <= hi) if hi == 45 else (freqs < hi))].sum(axis=-1) * df
            for lo, hi in BANDS
        ]
        feats[start:start + len(batch_ids)] = np.log(np.maximum(np.concatenate(pows, axis=1), 1e-12))
    if not np.isfinite(feats).all():
        raise ValueError("Non-finite bandpower features")
    return feats


def fit_balanced_bandpower_teacher(bp_map, train_rows, l2=1.0):
    """Fit class-balanced, participant-weighted L2 logistic teacher strictly inside training resting subjects."""
    X = np.vstack([bp_map[int(i)] for i in train_rows.index])
    sub_counts = train_rows.drop_duplicates("subject")["diagnosis"].value_counts().reindex(CLASSES)
    cw = {c: len(train_rows.drop_duplicates("subject")) / (float(len(CLASSES)) * sub_counts[c]) for c in CLASSES}
    w = (1.0 / train_rows.groupby("subject")["subject"].transform("size").to_numpy()) * train_rows["diagnosis"].map(cw).to_numpy()
    mean = np.average(X, axis=0, weights=w)
    scale = np.sqrt(np.average((X - mean) ** 2, axis=0, weights=w))
    scale[scale < 1e-12] = 1.0
    design = np.column_stack(((X - mean) / scale, np.ones(len(X))))
    truth = pd.get_dummies(pd.Categorical(train_rows["diagnosis"], categories=CLASSES)).to_numpy(float)

    def objective(flat):
        coef = flat.reshape(design.shape[1], len(CLASSES))
        logits = design @ coef
        loss = w @ (logsumexp(logits, axis=1) - (logits * truth).sum(axis=1)) + 0.5 * l2 * np.sum(coef[:-1] ** 2)
        grad = design.T @ ((softmax(logits, axis=1) - truth) * w[:, None])
        grad[:-1] += l2 * coef[:-1]
        return loss, grad.ravel()

    opt = minimize(objective, np.zeros(design.shape[1] * len(CLASSES)), jac=True, method="L-BFGS-B", options={"maxiter": 1000})
    if not opt.success:
        raise RuntimeError(opt.message)
    coef = opt.x.reshape(design.shape[1], len(CLASSES))
    probs = softmax(((X - mean) / scale) @ coef[:-1] + coef[-1], axis=1)
    df = train_rows[["subject"]].copy()
    df[CLASS_LIST] = probs
    return df.groupby("subject")[CLASS_LIST].mean()


def sample_rate_balanced_target(target_rate_groups, target_len, rng, per_person):
    """Sample balanced target indices per participant giving equal weight to each recorded flicker rate."""
    chunks = []
    drawn = 0
    while drawn < target_len:
        part_ids = []
        for rate_dict in target_rate_groups:
            rates = list(rate_dict.keys())
            chosen_rates = rng.choice(rates, size=per_person, replace=True)
            for r in chosen_rates:
                pool = rate_dict[r]
                part_ids.append(pool[int(rng.integers(len(pool)))])
        part = np.asarray(part_ids, dtype=np.int64)
        rng.shuffle(part)
        chunks.append(part)
        drawn += len(part)
    return np.concatenate(chunks)[:target_len]


def fit_unified_fold(
    torch,
    cache,
    bp_map,
    source,
    target,
    validation,
    labels,
    epochs,
    device,
    seed,
    *,
    mode="paired_distill",
    hybrid_bp_weight=0.5,
    teacher_epochs=10,
    lr=5e-4,
    horizon_epochs=MAX_EPOCHS,
    coral_weight=12.0,
    im_weight=0.05,
    distill_weight=1.0,
    alpha_sim_prob=0.45,
    conn_dropout=0.45,
    src_per_person=48,
    tgt_per_person=TGT_PER_PERSON,
):
    """Train one inner validation fold or outer seed model using hybrid resting teacher + rate-balanced KL."""
    if validation is not None and target is not None and set(target["subject"]).intersection(validation["subject"]):
        raise ValueError("Validation subject present in target adaptation data")
    assert (labels[source.index] >= 0).all()
    if target is not None:
        assert (labels[target.index] == -1).all()

    if mode == "paired_distill":
        if target is None or not set(target["subject"]).issubset(set(source["subject"])):
            raise ValueError("Paired distillation requires every target participant to appear in source")
        teacher, _ = fit_unified_fold(
            torch, cache, bp_map, source, None, None, labels, teacher_epochs,
            device, seed + 50000, mode="source_only", lr=lr, horizon_epochs=teacher_epochs,
            alpha_sim_prob=alpha_sim_prob, conn_dropout=conn_dropout, src_per_person=src_per_person,
        )
        neural_probs, _ = predict_models(torch, [teacher], cache, source, device)
        neural_tbl = neural_probs.set_index("subject")[CLASS_LIST]
        if hybrid_bp_weight > 0:
            bp_tbl = fit_balanced_bandpower_teacher(bp_map, source)
            teacher_tbl = (1.0 - hybrid_bp_weight) * neural_tbl + hybrid_bp_weight * bp_tbl.loc[neural_tbl.index]
        else:
            teacher_tbl = neural_tbl
        soft = np.zeros((len(labels), len(CLASSES)), dtype=np.float32)
        soft[target.index] = teacher_tbl.loc[target["subject"], CLASS_LIST].to_numpy(dtype=np.float32)
        del teacher

    torch.manual_seed(seed)
    source_rng = np.random.default_rng(seed)
    target_rng = np.random.default_rng(seed + 10000)
    model = make_connectivity_cdan_model(torch, mode="cdan", conn_dropout=conn_dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.1)
    weights = class_weights(torch, source, device, True)

    freqs = torch.fft.rfftfreq(N_TIME, d=1.0 / FS, device=device)
    alpha_freqs_mask = ((freqs >= 7.5) & (freqs <= 13.0)).to(torch.float32)

    source_groups = [g.index.to_numpy() for _, g in source.groupby("subject")]
    target_rate_groups = None
    if target is not None:
        target_rate_groups = [
            {int(hz): hz_grp.index.to_numpy() for hz, hz_grp in sub_grp.groupby("nominal_hz")}
            for _, sub_grp in target.groupby("subject")
        ]

    history = []
    for epoch in range(epochs):
        model.train()
        src = sample_per_person(source_groups, source_rng, src_per_person)
        tgt = (
            sample_rate_balanced_target(target_rate_groups, len(src), target_rng, tgt_per_person)
            if target_rate_groups is not None
            else None
        )
        for start in range(0, len(src), BATCH):
            sb = src[start:start + BATCH]
            if len(sb) < 4:
                continue
            xs_raw = torch.from_numpy(cache[sb]).to(device)
            ys = torch.from_numpy(labels[sb]).to(device)
            xs = augment_domain_eeg(
                torch, xs_raw, is_source=True, alpha_sim_prob=alpha_sim_prob, alpha_freqs_mask=alpha_freqs_mask
            )
            optimizer.zero_grad(set_to_none=True)
            fs = model.encode(xs)
            ls = model.diagnosis(fs)
            loss_cls = torch.nn.functional.cross_entropy(ls, ys, weight=weights, label_smoothing=0.05)
            loss = loss_cls

            if tgt is not None:
                tb = tgt[start:start + len(sb)]
                xt = augment_domain_eeg(torch, torch.from_numpy(cache[tb]).to(device), is_source=False)
                ft = model.encode(xt)
                lt = model.diagnosis(ft)
                pt = lt.softmax(dim=1)
                soft_t = torch.from_numpy(soft[tb]).to(device)
                kl = torch.nn.functional.kl_div(lt.log_softmax(dim=1), soft_t, reduction="batchmean")
                loss = loss + distill_weight * kl
                if coral_weight > 0:
                    loss = loss + coral_weight * coral_loss(torch, fs, ft)
                if im_weight > 0:
                    mean_pt = pt.mean(dim=0)
                    loss = loss + im_weight * (entropy_vec(torch, pt).mean() - entropy_vec(torch, mean_pt))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        scheduler.step()

        if validation is not None:
            pred, _ = predict_models(torch, [model], cache, validation, device)
            history.append(dict(epoch=epoch + 1, balanced_accuracy=float(recalls(pred).mean())))
    return model, history


def run_experiment(args):
    import torch

    base_data = inputs()
    matched_raw = matched_rest(base_data)
    paired_people = base_data.loc[base_data["dataset"].eq(PHOTO), KEY].drop_duplicates()
    packed_photo = load_packed_photic(args.photo_manifest, paired_people)

    extra = extra_resting_rows(base_data) if args.extra_rest else base_data.iloc[0:0].copy()
    rest_base = base_data[base_data["dataset"].eq(REST)].copy()
    n_rest = len(rest_base) + len(extra)
    all_data = pd.concat([rest_base, extra, packed_photo], ignore_index=True)
    all_rest = all_data.iloc[:n_rest]
    photo = all_data.iloc[n_rest:]

    match_cols = ["subject", "dataset", "start_sample", "end_sample"]
    matched = (
        all_rest.reset_index()
        .merge(matched_raw[match_cols], on=match_cols, validate="one_to_one")
        .set_index("index")
        .sort_index()
    )
    matched.index.name = None
    assert len(matched) == len(matched_raw)

    # Strict disjointness checks across all 20 inner splits
    for outer in sorted(base_data["test_fold"].unique()):
        dev = all_rest[all_rest["test_fold"].ne(outer)]
        test = all_data[all_data["test_fold"].eq(outer)]
        assert set(dev["subject"]).isdisjoint(test["subject"])
        for inner in sorted(base_data[base_data["test_fold"].ne(outer)]["test_fold"].unique()):
            val = matched[matched["test_fold"].eq(inner)]
            train = dev[dev["test_fold"].ne(inner)]
            adapt = adaptation_rows(photo, train[train["subject"].isin(paired_people["subject"])])
            if adapt["test_fold"].isin([inner, outer]).any() or set(train["subject"]).intersection(val["subject"]):
                raise ValueError("Participant split violation")

    extra_n = int(extra["subject"].nunique()) if len(extra) else 0
    print(
        f"Validated {all_rest['subject'].nunique()} resting participants (73 paired + {extra_n} extra rest), "
        f"{len(photo)} photic windows (guard={args.photo_guard}) and {len(matched)} matched resting windows.",
        flush=True,
    )
    if not (args.smoke or args.train):
        return None

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the active Python environment")

    start = time.perf_counter()
    epochs = 1 if args.smoke else args.max_epochs
    folds = [1] if args.smoke else list(range(1, 6))
    n_seeds = 1 if args.smoke else args.seeds
    mode_tag = "smoke" if args.smoke else "full"
    exp_name = args.experiment_name or (
        f"unified_fusion_{'extra87' if args.extra_rest else '73'}_guard{args.photo_guard}"
    )
    out = OUTPUTS / exp_name / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + mode_tag)
    out.mkdir(parents=True)
    print(out, flush=True)

    raw_hashes = verify_raw(all_data)
    labels = pd.Categorical(all_data["diagnosis"], categories=CLASSES).codes.astype("int64")
    labels[all_data["dataset"].eq(PHOTO).to_numpy()] = -1

    predictions, histories, fold_info = [], [], []
    omission_rows, photo_win_frames = [], []

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache, channels = build_cache(all_data, Path(tmp) / "windows.bin", guard=GUARD, photo_guard=args.photo_guard)
        try:
            rest_indices = all_rest.index.to_numpy()
            bp_arr = compute_rest_bandpower_features(cache, rest_indices)
            bp_map = {int(idx): bp_arr[pos] for pos, idx in enumerate(rest_indices)}

            for outer in folds:
                fold_start = time.perf_counter()
                dev = all_rest[all_rest["test_fold"].ne(outer)]
                test_rest = all_rest[all_rest["test_fold"].eq(outer)]
                assert set(dev["subject"]).isdisjoint(test_rest["subject"])

                scores = []
                inner_folds = sorted(base_data[base_data["test_fold"].ne(outer)]["test_fold"].unique())
                for inner in inner_folds[:1] if args.smoke else inner_folds:
                    val = matched[matched["test_fold"].eq(inner)]
                    train = dev[dev["test_fold"].ne(inner)]
                    tgt = adaptation_rows(photo, train[train["subject"].isin(paired_people["subject"])])
                    _, hist = fit_unified_fold(
                        torch, cache, bp_map, train, tgt, val, labels, epochs, device,
                        SEED + outer * 10 + int(inner),
                        teacher_epochs=1 if args.smoke else args.teacher_epochs,
                        hybrid_bp_weight=args.hybrid_bp_weight,
                        lr=args.lr,
                        horizon_epochs=epochs,
                        coral_weight=args.coral_weight,
                        im_weight=args.im_weight,
                        distill_weight=args.distill_weight,
                        alpha_sim_prob=args.alpha_sim_prob,
                        conn_dropout=args.conn_dropout,
                        src_per_person=args.src_per_person,
                    )
                    histories.extend(dict(outer=outer, inner=int(inner), **r) for r in hist)
                    scores.append([r["balanced_accuracy"] for r in hist])

                chosen = int(smooth_scores(scores).argmax()) + 1
                dev_tgt = adaptation_rows(photo, dev[dev["subject"].isin(paired_people["subject"])])
                seed_models, state_bundle = [], {}
                for s_idx in range(n_seeds):
                    m, _ = fit_unified_fold(
                        torch, cache, bp_map, dev, dev_tgt, None, labels, chosen, device,
                        SEED + outer * 100 + s_idx,
                        teacher_epochs=1 if args.smoke else args.teacher_epochs,
                        hybrid_bp_weight=args.hybrid_bp_weight,
                        lr=args.lr,
                        horizon_epochs=chosen,
                        coral_weight=args.coral_weight,
                        im_weight=args.im_weight,
                        distill_weight=args.distill_weight,
                        alpha_sim_prob=args.alpha_sim_prob,
                        conn_dropout=args.conn_dropout,
                        src_per_person=args.src_per_person,
                    )
                    seed_models.append(m)
                    state_bundle[f"seed_{s_idx}"] = m.state_dict()
                torch.save(state_bundle, out / f"fold_{outer}.pt")

                conditions = {
                    "eyes_closed": test_rest,
                    "eyes_closed_matched": matched[matched["test_fold"].eq(outer)],
                    "photic": photo[photo["test_fold"].eq(outer)],
                }
                for cond_name, rows in conditions.items():
                    pred, win_probs = predict_models(torch, seed_models, cache, rows, device)
                    predictions.append(pred.assign(condition=cond_name))
                    if cond_name == "photic":
                        win_probs = win_probs.copy()
                        win_probs["nominal_hz"] = rows["nominal_hz"].to_numpy()
                        win_probs["start_sample"] = rows["start_sample"].to_numpy()
                        win_probs["end_sample"] = rows["end_sample"].to_numpy()
                        photo_win_frames.append(win_probs)
                        eq_pred = aggregate_windows(win_probs, equal_rate=True)[pred.columns]
                        predictions.append(eq_pred.assign(condition="photic_equal_rate"))

                fold_info.append(dict(outer=outer, epochs=chosen, seeds=n_seeds, elapsed_seconds=time.perf_counter() - fold_start))
                print(f"Completed fold {outer}, refit {n_seeds} seed(s) for {chosen} epoch(s)", flush=True)
                del seed_models, state_bundle
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        finally:
            close_memmap(cache)

    win_all = pd.concat(photo_win_frames, ignore_index=True)
    win_all.to_csv(out / "photic_window_predictions.csv", index=False)
    stab_df = compute_stability(win_all)
    stab_df.to_csv(out / "participant_stability.csv", index=False)

    pred_df = pd.concat(predictions, ignore_index=True)
    metrics = []
    for condition, frame in pred_df.groupby("condition"):
        r = recalls(frame)
        metrics.append(dict(
            condition=condition,
            participants=len(frame),
            balanced_accuracy=float(r.mean()),
            **{"recall_" + c: float(r[c]) for c in CLASSES},
        ))

    if not args.smoke and (ROOT / "results/photic_equal_rate/participant_predictions.csv").exists():
        ref_eq = pd.read_csv(ROOT / "results/photic_equal_rate/participant_predictions.csv").query("aggregation == 'equal_rate'")
        cur_eq = pred_df.query("condition == 'photic_equal_rate'")
        comp = paired_bootstrap_delta(cur_eq, ref_eq)
        (out / "comparison_vs_equal_rate_ref.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    matched[matched["test_fold"].isin(folds)].to_csv(out / "matched_windows.csv", index=False)
    pred_df.to_csv(out / "participant_predictions.csv", index=False)
    pd.DataFrame(histories).to_csv(out / "validation_history.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)

    manifest_rel = Path(args.photo_manifest).relative_to(ROOT).as_posix() if Path(args.photo_manifest).is_relative_to(ROOT) else str(args.photo_manifest)
    record = dict(
        mode=mode_tag,
        extra_rest_cohort=args.extra_rest,
        source_participants=int(all_rest["subject"].nunique()),
        extra_rest_subjects=sorted(extra["subject"].unique().tolist()) if len(extra) else [],
        photo_manifest=manifest_rel,
        photo_guard=args.photo_guard,
        packed_windows=int(len(photo)),
        hybrid_bp_weight=args.hybrid_bp_weight,
        teacher_epochs=1 if args.smoke else args.teacher_epochs,
        coral_weight=args.coral_weight,
        im_weight=args.im_weight,
        distill_weight=args.distill_weight,
        alpha_sim_prob=args.alpha_sim_prob,
        conn_dropout=args.conn_dropout,
        src_per_person=args.src_per_person,
        folds=fold_info,
        seed=SEED,
        refit_seeds=n_seeds,
        max_epochs=epochs,
        lr=args.lr,
        channels=channels,
        classes=CLASS_LIST,
        elapsed_seconds=time.perf_counter() - start,
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        raw_sha256=raw_hashes,
        file_sha256={
            **{
                p.as_posix(): checksum(ROOT / p)
                for p in [*FILES, Path("scripts/train_connectivity_cdan.py"), Path("scripts/train_spectral_cdan.py"), Path("scripts/train_unified_fusion_distill.py")]
            },
            manifest_rel: checksum(Path(args.photo_manifest)),
        },
    )
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(pd.DataFrame(metrics).to_string(index=False))
    print(
        f"Photic stability (equal_rate): {int(stab_df['equal_rate_flips'].gt(0).sum())} of {int(stab_df['eligible'].sum())} "
        f"changed (flips={int(stab_df['equal_rate_flips'].fillna(0).sum())})."
    )
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--train", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--extra-rest", dest="extra_rest", action="store_true", default=True)
    parser.add_argument("--no-extra-rest", dest="extra_rest", action="store_false")
    parser.add_argument("--photo-manifest", type=Path, default=ROOT / "results/photic_coverage/packed_candidates.csv")
    parser.add_argument("--photo-guard", type=int, default=GUARD)
    parser.add_argument("--experiment-name", default="")
    parser.add_argument("--max-epochs", type=int, default=25)
    parser.add_argument("--teacher-epochs", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--hybrid-bp-weight", type=float, default=0.5)
    parser.add_argument("--distill-weight", type=float, default=1.0)
    parser.add_argument("--coral-weight", type=float, default=12.0)
    parser.add_argument("--im-weight", type=float, default=0.05)
    parser.add_argument("--alpha-sim-prob", type=float, default=0.45)
    parser.add_argument("--conn-dropout", type=float, default=0.45)
    parser.add_argument("--src-per-person", type=int, default=48)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_experiment(parse_args())
