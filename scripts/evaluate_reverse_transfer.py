"""Frozen photic spectral CNN and fold-local photic logistic regression on unseen people."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.special import softmax
import torch

from evaluate_equal_rate_photic import aggregate_windows, paired_bootstrap_delta
from evaluate_frozen_photic import KEY
from train_bandpower_baseline import (
    CLASSES, OUTPUTS, PHOTO, REST, ROOT, checksum, extract, fit_source, inputs, verify_raw,
)
from train_source_cnn import build_cache, recalls
from train_spectral_cdan import close_memmap, make_dual_model, predict_models
from train_supervised_photic_reference import window_manifest

CNN = ROOT / "results/supervised_photic_cnn/20261210T092347448788Z_full"
LR = ROOT / "results/supervised_photic_reference/20261210T054820862667Z_full"
COLS = CLASSES.tolist()
COORD = KEY + ["dataset", "start_sample", "end_sample"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inventory():
    frozen = pd.read_csv(LR / "windows.csv")
    cols = COORD + ["nominal_hz"]
    def ordered(frame):
        return frame[cols].sort_values(COORD).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(frozen), ordered(window_manifest()), check_dtype=False)
    rest = inputs().query("dataset == @REST")
    photo = frozen[frozen.dataset == PHOTO]
    data = pd.concat([photo, rest], ignore_index=True)
    require(len(rest) == 24829 and len(photo) == 255, "Unexpected window inventory")
    ids = pd.MultiIndex.from_frame(data[COORD])
    require(ids.is_unique, "Duplicate window")
    data["matched"] = ids.isin(pd.MultiIndex.from_frame(frozen[frozen.dataset == REST][COORD]))
    require(data.matched.sum() == 255, "Missing matched resting windows")
    people = pd.read_csv(ROOT / "baseline_inputs/participant_folds.csv")[KEY].sort_values(KEY)
    require(people.subject.is_unique and len(people) == 73 and set(people.test_fold) == set(range(1, 6)),
            "Invalid participant folds")
    for subset in (rest, photo, data[data.matched]):
        pd.testing.assert_frame_equal(subset[KEY].drop_duplicates().sort_values(KEY).reset_index(drop=True),
                                      people.reset_index(drop=True))
    meta = json.loads((CNN / "run.json").read_text())
    require(meta["classes"] == COLS and [(x["fold"], x["seeds"]) for x in meta["folds"]]
            == [(i, 3) for i in range(1, 6)], "Unexpected checkpoint metadata")
    return data, people, meta


def models_for(fold, device):
    bundle = torch.load(CNN / f"fold_{fold}.pt", map_location="cpu", weights_only=True)
    require(set(bundle) == {f"seed_{i}" for i in range(3)}, "Incomplete fold")
    models = []
    for key in sorted(bundle):
        model = make_dual_model(torch, mode="source_only")
        model.load_state_dict(bundle[key], strict=True)
        models.append(model.eval().to(device))
    return models


def replay_check(pred, model, expected):
    ref = expected[expected.test_fold == pred.test_fold.iloc[0]].set_index(KEY).sort_index()
    got = pred.set_index(KEY).sort_index()
    pd.testing.assert_index_equal(got.index, ref.index)
    error = float(np.abs(got[COLS].to_numpy() - ref[COLS].to_numpy()).max())
    require(error <= 0.001 and got.prediction.equals(ref.prediction),
            f"{model} photic replay differs from archive (max error {error})")
    return error


def evaluate(data, features, cache, device):
    refs = {"bandpower": pd.read_csv(LR / "participant_predictions.csv").query("arm == 'photic_supervised'"),
            "spectral_cnn": pd.read_csv(CNN / "participant_predictions.csv")}
    results, audit = [], []
    photo = data[data.dataset == PHOTO]
    train_x = features.loc[photo.index].groupby([photo[k] for k in KEY]).mean()
    meta = train_x.index.to_frame(index=False)
    for fold in range(1, 6):
        train = meta[meta.test_fold != fold]
        held = data[data.test_fold == fold]
        test_ids = set(held.subject)
        require(not set(train.subject) & test_ids and len(train) + len(test_ids) == 73,
                "Training and test subjects are not disjoint")
        mean, scale, coef = fit_source(train_x.to_numpy()[train.index], train)
        models = models_for(fold, device)
        record = dict(fold=fold, train=len(train), test=len(test_ids), checkpoint_sha256=checksum(CNN / f"fold_{fold}.pt"))
        for condition, rows in (("photic", held[held.dataset == PHOTO]),
                                ("eyes_closed_matched", held[held.matched]),
                                ("eyes_closed", held[held.dataset == REST])):
            avg = features.loc[rows.index].groupby([rows[k] for k in KEY]).mean()
            prob = softmax(((avg.to_numpy() - mean) / scale) @ coef[:-1] + coef[-1], axis=1)
            lr = avg.index.to_frame(index=False)
            lr[COLS] = prob
            lr["prediction"] = CLASSES[prob.argmax(axis=1)]
            lr["windows"] = lr.subject.map(rows.subject.value_counts())
            cnn, win = predict_models(torch, models, cache, rows, device)
            if condition == "photic":
                cnn = aggregate_windows(win.assign(nominal_hz=rows.nominal_hz), equal_rate=True)
            for name, pred in (("bandpower", lr), ("spectral_cnn", cnn)):
                require(pred.subject.is_unique and set(pred.subject) == test_ids and
                        np.isfinite(pred[COLS]).all().all(), "Invalid held-out predictions")
                if condition == "photic":
                    record[name + "_max_error"] = replay_check(pred, name, refs[name])
                results.append(pred.assign(model=name, condition=condition))
        audit.append(record)
        print(f"Fold {fold}/5 verified and evaluated ({len(test_ids)} held out)", flush=True)
    return pd.concat(results, ignore_index=True), pd.DataFrame(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--check", action="store_true", help="Check manifests and load all checkpoints only")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    data, people, meta = inventory()
    print("Verified 73 participants, 255 photic, 255 matched and 24,829 full rest windows.", flush=True)
    if args.check:
        for fold in range(1, 6):
            models_for(fold, args.device)
        print("Loaded all 15 spectral CNN networks. No EEG inference performed.")
        return
    raw = verify_raw(data)
    require(raw == json.loads((LR / "run.json").read_text())["raw_sha256"] and
            all(raw.get(k) == v for k, v in meta["raw_sha256"].items()), "Archived EEG mismatch")
    print(f"Verified {len(raw)} files. Extracting bandpower.", flush=True)
    features = pd.DataFrame(extract(data))
    print("Preparing two-second CNN windows.", flush=True)
    OUTPUTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUTS) as temp:
        cache, channels = build_cache(data, Path(temp) / "windows.bin")
        try:
            require(channels == meta["channels"], "Channel order mismatch")
            pred, audit = evaluate(data, features, cache, args.device)
        finally:
            close_memmap(cache)
    scores, comparisons = [], []
    for (name, condition), group in pred.groupby(["model", "condition"]):
        r = recalls(group)
        scores.append(dict(model=name, condition=condition, participants=len(group),
                           correct=int(group.prediction.eq(group.diagnosis).sum()), balanced_accuracy=r.mean(),
                           **{"recall_" + c: r[c] for c in COLS}))
        if condition != "photic":
            control = pred[(pred.model == name) & (pred.condition == "photic")]
            comparisons.append(dict(model=name, left=condition, right="photic",
                                    **paired_bootstrap_delta(group, control)))
    out = OUTPUTS / "reverse_transfer" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    metrics = pd.DataFrame(scores)
    for key, table in {"metrics": metrics, "participant_predictions": pred, "comparisons": pd.DataFrame(comparisons),
                       "split_audit": audit, "windows": data, "folds": people}.items():
        table.to_csv(out / f"{key}.csv", index=False)
    record = dict(training="photic only", device=args.device, torch=str(torch.__version__),
                  spectral_cnn=CNN.name, bandpower=LR.name, raw_sha256=raw, script_sha256=checksum(Path(__file__)),
                  matched_rest="255 archived windows, duration matched within person, subset of full rest",
                  pooling="CNN equal rate on photic, mean probability on rest. LR mean log power per person.",
                  contrast="rest minus photic BA, paired diagnosis-stratified bootstrap, seed 42, 20000 draws")
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False), out, sep="\n")


if __name__ == "__main__":
    main()
