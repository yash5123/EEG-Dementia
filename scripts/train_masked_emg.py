"""Compare random, resting-only and mixed masked EEG initialization on fixed participant folds."""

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

import numpy as np
import pandas as pd
import scipy
import torch
from torch import nn

import audit_continuous_eeg as audit
import run_emg_robust_distillation as emg
from audit_photic_recovery import CHANNELS, PHOTO, REST, ROOT, TABLES, check, checksum, clean_window, tests
from train_recovery_emg import FoldCache, REFERENCE, PINNED
from train_spectral_cdan import make_dual_model

OUT = emg.OUTPUTS / "masked_emg"
MANIFEST = TABLES / "pretraining_2s.csv"
PINS = {
    MANIFEST: "95a42c28cb3afe76285b05a83114b59c0c6a924668f33f87727e1354e81391d8",
    TABLES / "paired_windows.csv": "88161dc735f79094b4541e253bb201274677d3293dc7ce0c4cabf01a597d07af",
    **{p: h for p, h in PINNED.items() if "paired_1.6s" not in p.name},
}
ARMS = ("scratch", "rest", "mixed")
PRIMARY = "photic_equal_rate"
C = emg.CLASSES.tolist()
PARTS = ("temporal", "spectral", "fuse")
ORDER = ["subject", "diagnosis", "test_fold"]
FOLDS = set(range(1, 6))


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def data():
    for p, h in PINS.items():
        check(digest(p) == h, "Changed input " + str(p))
    base = emg.inputs()
    matched = emg.matched_rest(base)
    pd.testing.assert_frame_equal(
        matched.reset_index(drop=True), pd.read_csv(REFERENCE / "matched_windows.csv"), check_dtype=False
    )
    packed = emg.manifests().query("layout=='packed'").drop(columns="layout")
    all_rows = pd.concat([base, packed], ignore_index=True)
    rest = all_rows[all_rows.dataset == REST]
    photo = all_rows.iloc[len(base) :]
    pre = pd.read_csv(MANIFEST)
    check((len(rest), len(photo), len(matched)) == (24829, 255, 221), "Downstream counts")
    check(
        pre.dataset.value_counts().to_dict() == {REST: 18933, PHOTO: 1104}
        and set(pre.subject) == set(rest.subject) == set(photo.subject)
        and set(pre.columns) == {"subject", "dataset", "support_start"},
        "Unexpected SSL pool",
    )
    return all_rows, rest, photo, matched, pre


def build_unlabelled(pre, path):
    inventory = (
        pd.read_csv(TABLES / "recordings.csv").query("source=='raw'").set_index(["subject", "dataset"])
    )
    overlaps = pd.read_csv(TABLES / "overlaps.csv").set_index("subject")
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("source=='raw'")
    cache = np.memmap(path, mode="w+", dtype="float32", shape=(len(pre), 19, 1000))
    try:
        for (sid, ds), g in pre.groupby(["subject", "dataset"]):
            file, x, names = audit.read_signal(inventory.loc[sid, ds])
            check(names == CHANNELS and sid != audit.BLOCKED, "Montage or quarantine")
            prefix = "closed" if ds == REST else "photo"
            a, b = [
                round(overlaps.loc[sid, prefix + "_" + edge + "_seconds"] * audit.FS)
                for edge in ("start", "end")
            ]
            bad = audit.artifact_mask(x, flags[(flags.subject == sid) & (flags.dataset == ds)])
            bad[max(0, a - audit.GUARD) : b + audit.GUARD] = True
            if ds == PHOTO:
                outside, marked, edges, _ = audit.protocol(file, x.shape[1], sid)
                bad |= outside | marked
            else:
                edges = [0, x.shape[1]]
            last = 0
            for row in g.itertuples():
                s = row.support_start
                t = s + audit.SPAN
                check(
                    last <= s
                    and t <= x.shape[1]
                    and not bad[s:t].any()
                    and t <= edges[np.searchsorted(edges, s, side="right")],
                    sid + " unsafe support",
                )
                last = t
                raw = x[:, s:t]
                y = clean_window(raw)
                check(np.ptp(raw, axis=1).max() <= 500 and tests(y)[0], sid + " QC")
                cache[row.Index] = y / 20.0
        cache.flush()
        return cache
    except BaseException:
        emg.close_memmap(cache)
        raise


def partition(dataset, outer, inner):
    rows, rest, photo, matched, pre = dataset
    src = rest[~rest.test_fold.isin([outer, inner])]
    ids = set(src.subject)
    tgt = photo[photo.subject.isin(ids)][["subject", "dataset", "test_fold"]]
    val = matched[matched.test_fold == inner] if inner else None
    held = set(rows.loc[rows.test_fold == outer, "subject"])
    valid = set(val.subject) if inner else set()
    pool = pre[pre.subject.isin(ids)]
    audit.validate_split(set(rest.subject), ids, valid, held, pool)
    check(
        set(tgt.subject) == ids
        and not tgt.test_fold.isin([outer, inner]).any()
        and (not inner or valid == set(rest.loc[rest.test_fold == inner, "subject"]))
        and len(held) in (14, 15)
        and not src.index.intersection(tgt.index).size,
        "Split mismatch",
    )
    return src, tgt, val, pool


def split_log(dataset, *, strategy=None):
    log = []
    for outer in sorted(FOLDS):
        for inner in sorted((FOLDS - {outer}) | {0}):
            src, tgt, val, pool = partition(dataset, outer, inner)
            for role, g in [
                ("pretrain_rest", pool[pool.dataset == REST]),
                ("pretrain_mixed", pool),
                ("rest_fit", src),
                ("adapt", tgt),
                ("validation", val),
                ("test", pd.concat(dataset[1:3]).query("test_fold==@outer")),
            ]:
                if strategy and role.startswith("pretrain_") and role != "pretrain_" + strategy:
                    continue
                if g is None:
                    continue
                log.append(
                    dict(
                        outer=outer,
                        inner=inner,
                        role=role,
                        subjects="|".join(sorted(g.subject.unique())),
                        rest=int(g.dataset.eq(REST).sum()),
                        photomark=int(g.dataset.eq(PHOTO).sum()),
                    )
                )
    return pd.DataFrame(log)


def mask_input(x):
    # Re-reference only visible channels so hidden voltages cannot enter the common average.
    n = len(x)
    idx = torch.rand(n, 19, device=x.device).argsort(dim=1)[:, :5]
    visible = torch.ones((n, 19), device=x.device, dtype=torch.bool).scatter_(1, idx, False).unsqueeze(-1)
    z = x * visible
    z = (z - z.sum(dim=1, keepdim=True) / 14) * visible
    patches = torch.rand(n, 10, device=x.device).argsort(dim=1)[:, :2]
    time_mask = torch.ones((n, 10), device=x.device).scatter_(1, patches, 0)
    return z * time_mask.repeat_interleave(100, dim=1).unsqueeze(1), idx


def draw(pool, rng, per_person):
    selections = []
    for rest, photo in pool:
        n = per_person // 4 if len(photo) else 0
        selections.append(rng.choice(rest, per_person - n, replace=len(rest) < per_person - n))
        if n:
            selections.append(rng.choice(photo, n, replace=len(photo) < n))
    return rng.permutation(np.concatenate(selections))


def pretrain(cache, pool, arm, seed, device, smoke):
    if arm == "scratch":
        return None, []
    check(arm in ARMS, "Unknown arm")
    chosen = pool if arm == "mixed" else pool[pool.dataset == REST]
    local = chosen.reset_index(drop=True)
    groups = [
        (g.index[g.dataset == REST].to_numpy(), g.index[g.dataset == PHOTO].to_numpy())
        for _, g in local.groupby("subject")
    ]
    check(all(len(rest) > 0 for rest, _ in groups), "No rest")
    # The sampler can only index a compact tensor containing the authorized training pool.
    x = torch.from_numpy(cache[chosen.index.to_numpy()]).to(device)
    torch.manual_seed(seed)
    model = make_dual_model(torch, mode="paired_distill").to(device)
    width = 2 * len(emg.BAND_EDGES_HZ)
    head = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 19 * width)).to(device)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.02)
    epochs = 1 if smoke else 20
    per_person = 8 if smoke else 64
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    rng = np.random.default_rng(seed + 20000)
    history = []
    for epoch in range(epochs):
        indices = draw(groups, rng, per_person)
        total = torch.zeros((), device=device)
        for off in range(0, len(indices), emg.BATCH):
            batch = x[torch.as_tensor(indices[off : off + emg.BATCH], device=device)]
            masked, idx = mask_input(batch)
            idx = idx.unsqueeze(-1).expand(-1, -1, width)
            with torch.no_grad():
                y = model.spectral.extractor(batch - batch.mean(dim=1, keepdim=True)).gather(1, idx)
            pred = head(model.encode(masked)).reshape(-1, 19, width).gather(1, idx)
            loss = nn.functional.smooth_l1_loss(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            total += loss.detach() * len(batch)
        schedule.step()
        value = float(total.item() / len(indices))
        check(np.isfinite(value), "Nonfinite pretraining loss")
        history.append(
            dict(
                epoch=epoch + 1,
                seed=seed,
                loss=value,
                examples=len(indices),
                photomark=int(local.iloc[indices].dataset.eq(PHOTO).sum()),
            )
        )
    return {name: getattr(model, name).state_dict() for name in PARTS}, history


def fit(dataset, cache, ssl, arm, outer, inner, seed, epochs, device, smoke):
    src, tgt, val, pool = partition(dataset, outer, inner)
    labels = np.full(len(cache), -1, dtype=np.int64)
    labels[src.index] = pd.Categorical(src.diagnosis, categories=C).codes
    check((labels >= 0).sum() == len(src) and (labels[tgt.index] == -1).all(), "Source labels")
    train_cache = FoldCache(cache, src, tgt, None)
    val_cache = FoldCache(cache, None, None, val) if inner else None
    state, losses = pretrain(ssl, pool, arm, seed, device, smoke)
    model, hist = emg.fit_emg_fold(
        torch,
        train_cache,
        src,
        tgt,
        val,
        labels,
        emg.build_lateral_profile(torch, CHANNELS, device),
        epochs,
        device,
        seed,
        teacher_epochs=1 if smoke else 8,
        encoder_state=state,
        validation_cache=val_cache,
    )
    return model, hist, [dict(outer=outer, inner=inner, **r) for r in losses]


def train_fold(dataset, cache, ssl, arm, outer, device, smoke, out, signature, *, strategy=None):
    strategy = strategy or arm
    start = time.perf_counter()
    rows, _, photo, matched, _ = dataset
    folder = out / arm / f"fold_{outer}"
    folder.mkdir(exist_ok=True, parents=True)
    done = folder / "complete.json"
    if done.exists():
        saved = json.loads(done.read_text())
        check(
            (saved["signature"], saved["arm"], saved["outer"]) == (signature, arm, outer)
            and all(checksum(folder / f) == h for f, h in saved["sha256"].items()),
            "Resume mismatch",
        )
        print("Reusing", arm, outer, flush=True)
        return
    scores, validation, losses = [], [], []
    inners = sorted(FOLDS - {outer})
    for inner in inners[:1] if smoke else inners:
        seed = emg.SEED + outer * 10 + inner
        _, history, loss = fit(
            dataset, cache, ssl, strategy, outer, inner, seed, 1 if smoke else emg.MAX_EPOCHS, device, smoke
        )
        scores.append([r["balanced_accuracy"] for r in history])
        validation.extend(dict(outer=outer, inner=inner, seed=seed, **r) for r in history)
        losses.extend(loss)
    check(np.isfinite(scores).all(), "Invalid validation history")
    chosen = int(emg.smooth_scores(scores).argmax()) + 1
    seeds = [emg.SEED + outer * 100 + i for i in range(1 if smoke else 3)]
    models = []
    for seed in seeds:
        model, _, loss = fit(dataset, cache, ssl, strategy, outer, 0, seed, chosen, device, smoke)
        models.append(model)
        losses.extend(loss)
    torch.save(
        {f"seed_{i}": {k: v.cpu() for k, v in m.state_dict().items()} for i, m in enumerate(models)},
        folder / "models.pt",
    )
    test = rows[rows.test_fold == outer]
    predictions = []
    for cond, g in [
        ("eyes_closed", test[test.dataset == REST]),
        ("eyes_closed_matched", matched[matched.test_fold == outer]),
        ("photic", photo[photo.test_fold == outer]),
    ]:
        pred, w = emg.predict_models(torch, models, cache, g, device)
        predictions.append(pred.assign(condition=cond))
        if cond == "photic":
            for col in ["nominal_hz", "start_sample", "end_sample"]:
                w[col] = g[col]
            predictions.append(emg.aggregate_windows(w, equal_rate=True).assign(condition=PRIMARY))
            w.to_csv(folder / "windows.csv", index=False)
    pd.concat(predictions).to_csv(folder / "predictions.csv", index=False)
    pd.DataFrame(validation).to_csv(folder / "validation.csv", index=False)
    files = ["predictions.csv", "validation.csv", "windows.csv", "models.pt"]
    if losses:
        pd.DataFrame(losses).to_csv(folder / "pretraining.csv", index=False)
        files.append("pretraining.csv")
    elapsed = time.perf_counter() - start
    write_json(
        done,
        dict(
            arm=arm,
            outer=outer,
            signature=signature,
            epochs=chosen,
            seeds=seeds,
            seconds=elapsed,
            sha256={name: checksum(folder / name) for name in files},
        ),
    )
    print(f"{arm} fold {outer} complete, {chosen} refit epoch(s), {elapsed:.1f}s", flush=True)


def summarize(out, dataset, folds, smoke, *, arms=ARMS, scratch="scratch", references=None, pairs=None):
    _, rest, photo, matched, _ = dataset
    selected = photo[photo.test_fold.isin(folds)]
    conds = {"eyes_closed": rest, "eyes_closed_matched": matched, "photic": photo, PRIMARY: photo}
    predictions, windows, histories, losses, metrics = [], [], [], [], []
    for arm in arms:

        def combine(name):
            return pd.concat(
                [pd.read_csv(out / arm / f"fold_{k}" / name) for k in folds], ignore_index=True
            ).assign(arm=arm)

        p = combine("predictions.csv")
        w = combine("windows.csv")
        keys = ORDER + ["nominal_hz", "start_sample", "end_sample"]
        pd.testing.assert_frame_equal(
            w[keys].sort_values(keys).reset_index(drop=True),
            selected[keys].sort_values(keys).reset_index(drop=True),
            check_dtype=False,
        )
        for g in [p, w]:
            check(
                g[C].ge(0).all().all() and np.allclose(g[C].sum(axis=1), 1, atol=2e-6, rtol=0),
                "Probabilities",
            )
        check(
            set(p.condition) == set(conds) and p[C].idxmax(axis=1).eq(p.prediction).all(),
            "Prediction mismatch",
        )
        for cond, frame in conds.items():
            g = p[p.condition == cond].sort_values("subject").reset_index(drop=True)
            expected = frame[frame.test_fold.isin(folds)].groupby(ORDER).size().reset_index(name="windows")
            pd.testing.assert_frame_equal(g[ORDER + ["windows"]], expected, check_dtype=False)
            if cond in (PRIMARY, "photic"):
                pooled = emg.aggregate_windows(w, equal_rate=cond == PRIMARY)
                check(np.allclose(g[C], pooled[C], atol=2e-6, rtol=0), "Pooling mismatch")
            r = emg.recalls(g)
            metrics.append(
                dict(
                    arm=arm,
                    condition=cond,
                    participants=len(g),
                    correct=int(g.prediction.eq(g.diagnosis).sum()),
                    balanced_accuracy=r.mean(),
                    **{"recall_" + c: r[c] for c in C},
                )
            )
        predictions.append(p)
        windows.append(w)
        histories.append(combine("validation.csv"))
        if arm != scratch:
            losses.append(combine("pretraining.csv"))
    for name, frames in [
        ("participant_predictions", predictions),
        ("photic_windows", windows),
        ("validation_history", histories),
        ("pretraining_history", losses),
    ]:
        pd.concat(frames).to_csv(out / (name + ".csv"), index=False)
    scores = pd.DataFrame(metrics)
    scores.to_csv(out / "metrics.csv", index=False)
    if smoke:
        print("Smoke checks passed. No research estimates from this run.")
        return
    results, changes = {}, []
    if references is None:
        references = {"archived": pd.read_csv(REFERENCE / "participant_predictions.csv")}
    if pairs is None:
        pairs = [("mixed", "scratch"), ("rest", "scratch"), ("mixed", "rest"), ("scratch", "archived")]
    for cond in conds:
        tables = {**dict(zip(arms, predictions)), **references}
        frames = {arm: p[p.condition == cond].sort_values("subject") for arm, p in tables.items()}
        data = pd.DataFrame({k: v.set_index(ORDER).prediction for k, v in frames.items()})
        check(len(data) == 73 and not data.isna().any().any(), "Unpaired participants")
        changes.append(data.reset_index().assign(condition=cond))
        results[cond] = {
            a + "_minus_" + b: emg.paired_bootstrap_delta(frames[a], frames[b]) for a, b in pairs
        }
    pd.concat(changes).to_csv(out / "participant_changes.csv", index=False)
    write_json(out / "comparisons.json", results)
    print(scores[scores.condition == PRIMARY].to_string(index=False))
    print(json.dumps(results[PRIMARY], indent=2))


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("verify-data", "smoke", "train"):
        action.add_argument("--" + name, action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    check(not args.resume or args.train, "Resume needs --train")
    device = torch.device(args.device)
    check(args.verify_data or device.type == "cpu" or torch.cuda.is_available(), "CUDA unavailable")
    return args, device


def verify_files(rows):
    hashes = emg.verify_raw(rows)
    expected = pd.read_csv(TABLES / "input_integrity.csv").set_index("path").sha256_after
    for name in list(hashes):
        if name.startswith(PHOTO + "/") and name.endswith("_eeg.set"):
            event = name.replace("_eeg.set", "_events.tsv")
            hashes[event] = checksum(ROOT / "data" / event)
            check(hashes[event] == expected.loc[event], "Events changed")
    check(len(hashes) == 292, "Raw data count")
    return hashes


def main():
    args, device = parse_args(__doc__)
    dataset = data()
    rows, _, _, matched, pre = dataset
    splits = split_log(dataset)
    print(
        "Checked 20 inner and 5 outer partitions, 73 participants, 20,037 pretraining windows.", flush=True
    )
    hashes = verify_files(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        ssl = build_unlabelled(pre, Path(tmp) / "ssl.bin")
        try:
            cache, channels = emg.build_cache(rows, Path(tmp) / "baseline.bin")
            try:
                check(channels == CHANNELS, "Channel order")
                print(
                    "Verified 292 raw and event files, 24,829 rest, 221 matched and 255 packed photic windows.",
                    flush=True,
                )
                if not args.verify_data:
                    run(args, device, dataset, cache, ssl, hashes, splits)
            finally:
                emg.close_memmap(cache)
        finally:
            emg.close_memmap(ssl)


def run_protocol(args, device, hashes, arms, primary, pins):
    mode = "smoke" if args.smoke else "full"
    folds = [1] if args.smoke else sorted(FOLDS)
    scripts = {
        Path(m.__file__).resolve()
        for m in list(sys.modules.values())
        if getattr(m, "__file__", None) and Path(m.__file__).resolve().parent == ROOT / "scripts"
    }
    return dict(
        mode=mode,
        arms=arms,
        primary=primary,
        folds=folds,
        classes=C,
        seed=emg.SEED,
        epochs=1 if args.smoke else 25,
        seeds=1 if args.smoke else 3,
        reference_epochs=1 if args.smoke else 8,
        reference_initialization="random",
        pretrain_epochs=1 if args.smoke else 20,
        pretrain_per_subject=8 if args.smoke else 64,
        mixed_photo_fraction=0.25,
        missing_photo="rest only",
        mask_channels=5,
        mask_time_blocks=2,
        objective="Smooth L1 on hidden-channel log band ratios and topographies",
        pretrain_lr=0.001,
        downstream_lr=0.0005,
        weight_decay=0.02,
        batch=emg.BATCH,
        bands=emg.BAND_EDGES_HZ,
        bootstrap_replicates=20000,
        bootstrap_seed=42,
        raw_sha256=hashes,
        inputs_lf_sha256={p.relative_to(ROOT).as_posix(): h for p, h in pins.items()},
        scripts_lf_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(scripts)},
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
    )


def start_run(args, protocol, root):
    signature = sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if args.resume:
        out = args.resume.resolve()
        check(out.parent == root.resolve() and out.name.endswith("_full"), "Invalid path")
        meta = json.loads((out / "run.json").read_text())
        check(
            meta["signature"] == signature and meta["status"] == "running", "Incompatible or finished run"
        )
    else:
        out = root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + protocol["mode"])
        out.mkdir()
        meta = dict(
            **protocol,
            signature=signature,
            status="running",
            commit=subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
            ).stdout.strip(),
        )
        write_json(out / "run.json", meta)
    print(out, flush=True)
    return out, meta, signature


def run(args, device, dataset, cache, ssl, hashes, splits):
    protocol = run_protocol(args, device, hashes, ARMS, "mixed_minus_scratch on photic_equal_rate", PINS)
    folds = protocol["folds"]
    out, meta, signature = start_run(args, protocol, OUT)
    splits.to_csv(out / "split_audit.csv", index=False)
    dataset[3].to_csv(out / "matched_windows.csv", index=False)
    for outer in folds:
        for arm in ARMS:
            train_fold(dataset, cache, ssl, arm, outer, device, args.smoke, out, signature)
    summarize(out, dataset, folds, args.smoke)
    finish_run(out, meta)


def finish_run(out, meta):
    meta.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(out / "run.json", meta)
    print("Completed", out, flush=True)


if __name__ == "__main__":
    main()
