"""Source-only temporal CNN with participant-disjoint nested epoch selection."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import pandas as pd

from eeg_signal import GUARD
from train_bandpower_baseline import (
    CLASSES, FILES, OUTPUTS, PHOTO, REST, ROOT, TABLES, checksum, inputs,
    prepare_signal, read_signal, verify_raw,
)

SEED = 42
BATCH = 64
PER_PERSON = 32


def matched_rest(data):
    rng = np.random.default_rng(SEED)
    selected = []
    for _, fold in data.groupby("test_fold", sort=True):
        for _, group in fold.groupby("subject", sort=True):
            rest = group[group.dataset == REST].index.to_numpy()
            selected.extend(rng.choice(rest, group.dataset.eq(PHOTO).sum(), replace=False))
    return data.loc[selected].copy()


def build_cache(data, path, *, guard=GUARD, photo_guard=None):
    records = pd.read_csv(TABLES/"recordings.csv").query("source=='raw'").set_index(["subject", "dataset"])
    overlaps = pd.read_csv(TABLES/"overlaps.csv").set_index("subject")
    flags = pd.read_csv(TABLES/"suspect_intervals.csv").query("source=='raw'")
    cache = np.memmap(path, mode="w+", dtype="float32", shape=(len(data), 19, 1000))
    order = None
    for (sid, ds), group in data.groupby(["subject", "dataset"]):
        _, raw, names = read_signal(records.loc[(sid, ds)])
        if order is not None and names != order:
            raise ValueError(f"Channel order changed for {sid} {ds}")
        order = names
        overlap = overlaps.loc[sid].copy()
        if overlap.classification == "candidate_only":
            for prefix in ["closed", "photo"]:
                overlap[prefix+"_end_seconds"] = overlap[prefix+"_start_seconds"]
        suspect = flags[(flags.subject == sid) & (flags.dataset == ds)]
        active_guard = photo_guard if (ds == PHOTO and photo_guard is not None) else guard
        _, _, _, signal = prepare_signal(raw, overlap, suspect, ds == PHOTO, guard=active_guard)
        for row in group.itertuples():
            y = signal[:, row.start_sample:row.end_sample]
            if y.shape != (19, 1000) or not np.isfinite(y).all():
                raise ValueError(f"Invalid window {row}")
            cache[row.Index] = (y-y.mean(axis=0)) / 20.0
    cache.flush()
    return cache, order


def make_model(torch):
    nn = torch.nn
    return nn.Sequential(
        nn.Conv1d(19, 32, 25, stride=2, padding=12), nn.BatchNorm1d(32), nn.ELU(),
        nn.AvgPool1d(4), nn.Conv1d(32, 48, 9, padding=4), nn.BatchNorm1d(48),
        nn.ELU(), nn.AvgPool1d(4), nn.Conv1d(48, 48, 5, padding=2),
        nn.BatchNorm1d(48), nn.ELU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        nn.Dropout(0.25), nn.Linear(48, len(CLASSES)),
    )


def predict(torch, model, cache, rows, device):
    model.eval()
    probs = []
    with torch.inference_mode():
        for start in range(0, len(rows), BATCH):
            ids = rows.index[start:start+BATCH].to_numpy()
            x = torch.from_numpy(cache[ids]).to(device)
            probs.append(model(x).softmax(dim=1).cpu().numpy())
    frame = rows[["subject", "diagnosis", "test_fold"]].copy()
    frame[CLASSES.tolist()] = np.concatenate(probs)
    frame = frame.groupby(["subject", "diagnosis", "test_fold"])[CLASSES.tolist()].mean().reset_index()
    frame["prediction"] = CLASSES[frame[CLASSES].to_numpy().argmax(axis=1)]
    frame["windows"] = frame.subject.map(rows.subject.value_counts())
    return frame


def recalls(frame):
    correct = frame.prediction.eq(frame.diagnosis)
    return correct.groupby(frame.diagnosis).mean().loc[CLASSES]


def class_weights(torch, source, device, enabled):
    if not enabled:
        return None
    counts = source.drop_duplicates("subject").diagnosis.value_counts().loc[CLASSES]
    weights = counts.sum() / (len(CLASSES) * counts.to_numpy())
    return torch.tensor(weights, dtype=torch.float32, device=device)


def fit(torch, cache, train, validation, labels, epochs, device, seed, *, balanced=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    weights = class_weights(torch, train, device, balanced)
    groups = [g.index.to_numpy() for _, g in train.groupby("subject")]
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        ids = np.concatenate([rng.choice(g, PER_PERSON, replace=len(g)<PER_PERSON) for g in groups])
        rng.shuffle(ids)
        for start in range(0, len(ids), BATCH):
            batch = ids[start:start+BATCH]
            optimizer.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(cache[batch]).to(device))
            loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(labels[batch]).to(device), weight=weights)
            loss.backward()
            optimizer.step()
        if validation is not None:
            pred = predict(torch, model, cache, validation, device)
            history.append(dict(epoch=epoch, balanced_accuracy=recalls(pred).mean()))
    return model, history


def run(data, matched, smoke, device_name, *, fit_fn=fit, experiment="source_cnn", extra_config=None):
    import torch
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the active Python environment")
    start = time.perf_counter()
    epochs = 1 if smoke else 20
    folds = [1] if smoke else list(range(1, 6))
    mode = "smoke" if smoke else "full"
    out = OUTPUTS/experiment/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"_"+mode)
    out.mkdir(parents=True)
    print(out, flush=True)
    raw_hashes = verify_raw(data)
    labels = pd.Categorical(data.diagnosis, categories=CLASSES).codes.astype("int64")
    labels[data.dataset.eq(PHOTO).to_numpy()] = -1
    predictions, histories, fold_info = [], [], []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache, channels = build_cache(data, Path(tmp)/"windows.bin")
        try:
            for outer in folds:
                fold_start = time.perf_counter()
                dev = data[data.test_fold.ne(outer) & data.dataset.eq(REST)]
                test = data[data.test_fold.eq(outer)]
                assert set(dev.subject).isdisjoint(test.subject)
                scores = []
                inner_folds = sorted(dev.test_fold.unique())
                for inner in inner_folds[:1] if smoke else inner_folds:
                    val = dev[dev.test_fold.eq(inner)]
                    train = dev[dev.test_fold.ne(inner)]
                    assert set(train.subject).isdisjoint(val.subject)
                    _, hist = fit_fn(torch, cache, train, val, labels, epochs, device, SEED+outer*10+int(inner))
                    histories.extend(dict(outer=outer, inner=int(inner), **r) for r in hist)
                    scores.append([r["balanced_accuracy"] for r in hist])
                chosen = int(np.mean(scores, axis=0).argmax())+1
                model, _ = fit_fn(torch, cache, dev, None, labels, chosen, device, SEED+outer*10)
                torch.save(model.state_dict(), out/f"fold_{outer}.pt")
                conditions = {"eyes_closed":test[test.dataset.eq(REST)], "photic":test[test.dataset.eq(PHOTO)],
                              "eyes_closed_matched":matched[matched.test_fold.eq(outer)]}
                for condition, rows in conditions.items():
                    pred = predict(torch, model, cache, rows, device)
                    predictions.append(pred.assign(condition=condition))
                fold_info.append(dict(outer=outer, epochs=chosen, elapsed_seconds=time.perf_counter()-fold_start))
                print(f"Completed fold {outer}, refit for {chosen} epoch(s)", flush=True)
        finally:
            del cache
    pred = pd.concat(predictions, ignore_index=True)
    metrics = []
    for condition, frame in pred.groupby("condition"):
        r = recalls(frame)
        metrics.append(dict(condition=condition, participants=len(frame), balanced_accuracy=r.mean(),
                            **{"recall_"+c:r[c] for c in CLASSES}))
    matched[matched.test_fold.isin(folds)].to_csv(out/"matched_windows.csv", index=False)
    pred.to_csv(out/"participant_predictions.csv", index=False)
    pd.DataFrame(histories).to_csv(out/"validation_history.csv", index=False)
    pd.DataFrame(metrics).to_csv(out/"metrics.csv", index=False)
    record = dict(mode=mode, folds=fold_info, seed=SEED, batch=BATCH, windows_per_person_per_epoch=PER_PERSON,
                  max_epochs=epochs, optimizer="AdamW", learning_rate=.001, weight_decay=.01,
                  input="CAR microvolts divided by 20", channels=channels, classes=CLASSES.tolist(),
                  parameters=sum(p.numel() for p in model.parameters()), elapsed_seconds=time.perf_counter()-start,
                  python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  device=torch.cuda.get_device_name(device) if device.type=="cuda" else str(device),
                  raw_sha256=raw_hashes, file_sha256={str(p):checksum(ROOT/p) for p in
                  [*FILES,Path("scripts/train_source_cnn.py")]})
    if extra_config:
        record.update(extra_config)
    (out/"run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="One inner split and one refit on outer fold 1, one epoch each.")
    mode.add_argument("--train", action="store_true", help="Five outer folds with four-way inner epoch selection.")
    parser.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    parser.add_argument("--balance-classes", action="store_true", help="Weight disease loss by inverse development participant class count.")
    args = parser.parse_args()
    data = inputs()
    matched = matched_rest(data)
    counts = data[data.dataset.eq(PHOTO)].groupby("subject").size()
    pd.testing.assert_series_equal(matched.groupby("subject").size(), counts)
    print(f"Validated {data.subject.nunique()} participants, {len(data)} windows and {len(matched)} matched resting windows.")
    if args.smoke or args.train:
        from functools import partial
        run(data, matched, args.smoke, args.device, fit_fn=partial(fit, balanced=args.balance_classes),
            experiment="source_cnn_balanced" if args.balance_classes else "source_cnn",
            extra_config={"class_balanced_loss":args.balance_classes})
