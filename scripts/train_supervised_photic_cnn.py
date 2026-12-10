"""Nested photic-only supervised CNN reference on the archived packed equal-rate cohort."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from evaluate_equal_rate_photic import aggregate_windows, paired_bootstrap_delta
from evaluate_frozen_photic import KEY, manifests
from train_spectral_cdan import (CLASSES, MAX_EPOCHS, OUTPUTS, ROOT, SEED, build_cache, checksum,
                                close_memmap, fit_fold, predict_models, recalls, smooth_scores, verify_raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", action="store_true")
    action.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    start = time.perf_counter()
    device = torch.device(args.device)
    rows = manifests().query("layout=='packed'").reset_index(drop=True)
    ref = ROOT / "results/photic_equal_rate"
    archived = pd.read_csv(ref / "window_predictions.csv")
    coords = KEY + ["start_sample","end_sample","nominal_hz"]
    pd.testing.assert_frame_equal(rows[coords].sort_values(coords).reset_index(drop=True),
                                  archived[coords].sort_values(coords).reset_index(drop=True))
    reference = pd.read_csv(ref / "participant_predictions.csv").query("aggregation=='equal_rate'").set_index(KEY).sort_index()
    rest_path = ROOT / "results/spectral_paired_distill_matchedval_packed/20261209T112943347875Z_full/participant_predictions.csv"
    rest = pd.read_csv(rest_path).query("condition=='eyes_closed'").set_index(KEY).sort_index()
    pd.testing.assert_series_equal(rows.groupby(KEY).size(), reference.windows, check_names=False)
    pd.testing.assert_index_equal(reference.index, rest.index)
    truth = reference.index.get_level_values("diagnosis")
    lost = rest.prediction.eq(truth) & reference.prediction.ne(truth)
    if lost.sum() != 11:
        raise ValueError("Reference subgroup differs from the archived 11 participants")
    hashes = verify_raw(rows)
    labels = pd.Categorical(rows.diagnosis, categories=CLASSES).codes.astype("int64")
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ("_smoke" if args.smoke else "_full")
    out = OUTPUTS / "supervised_photic_cnn" / run
    out.mkdir(parents=True)
    epochs = 1 if args.smoke else MAX_EPOCHS
    fold_records, histories, predictions = [], [], []
    print(f"Validated {len(reference)} participants, {len(rows)} packed photic windows. {out}", flush=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache, channels = build_cache(rows, Path(tmp)/"windows.bin")
        try:
            for outer in ([1] if args.smoke else range(1,6)):
                dev = rows[rows.test_fold.ne(outer)]
                test = rows[rows.test_fold.eq(outer)]
                assert set(dev.subject).isdisjoint(test.subject)
                curves = []
                for inner in sorted(dev.test_fold.unique())[:1 if args.smoke else None]:
                    train, val = dev[dev.test_fold.ne(inner)], dev[dev.test_fold.eq(inner)]
                    assert set(train.subject).isdisjoint(val.subject)
                    _, history = fit_fold(torch,cache,train,None,val,labels,epochs,device,
                                          SEED+10*outer+int(inner),mode="source_only",equal_rate_validation=True)
                    curves.append([r["balanced_accuracy"] for r in history])
                    histories.extend(dict(outer=outer,inner=int(inner),**r) for r in history)
                chosen = int(np.argmax(smooth_scores(curves))) + 1
                models = []
                for i in range(1 if args.smoke else 3):
                    m,_ = fit_fold(torch,cache,dev,None,None,labels,chosen,device,SEED+outer*100+i,mode="source_only")
                    models.append(m)
                torch.save({f"seed_{i}":m.state_dict() for i,m in enumerate(models)},out/f"fold_{outer}.pt")
                _,window = predict_models(torch,models,cache,test,device)
                predictions.append(aggregate_windows(window.assign(nominal_hz=test.nominal_hz),equal_rate=True))
                fold_records.append(dict(fold=outer,epochs=chosen,seeds=len(models)))
                print(f"Completed fold {outer}, refit for {chosen} epochs",flush=True)
        finally:
            close_memmap(cache)
    pred = pd.concat(predictions).set_index(KEY).sort_index()
    baseline = reference[reference.index.get_level_values("test_fold").isin([r["fold"] for r in fold_records])]
    pd.testing.assert_series_equal(pred.windows,baseline.windows)
    changed = pred[["prediction"]].join(baseline.prediction.rename("reference")).join(lost.rename("lost_at_transfer"))
    changed["correct"] = changed.prediction.eq(changed.index.get_level_values("diagnosis"))
    recovered = changed[changed.lost_at_transfer & changed.correct]
    r = recalls(pred.reset_index())
    report = dict(smoke=args.smoke, reference_ba=recalls(baseline.reset_index()).mean(), supervised_ba=r.mean(),
                  recalls=r.to_dict(), **paired_bootstrap_delta(pred.reset_index(),baseline.reset_index()),
                  subgroup_evaluated=int(changed.lost_at_transfer.sum()), recovered=len(recovered),
                  recovered_subjects=recovered.index.get_level_values("subject").tolist())
    pred.to_csv(out/"participant_predictions.csv")
    changed.to_csv(out/"participant_changes.csv")
    pd.DataFrame(histories).to_csv(out/"validation_history.csv",index=False)
    (out/"comparison.json").write_text(json.dumps(report,indent=2))
    (out/"run.json").write_text(json.dumps(dict(folds=fold_records, channels=channels,classes=CLASSES.tolist(),
        device=str(device),torch_version=str(torch.__version__), seed=SEED,elapsed_seconds=time.perf_counter()-start,
        raw_sha256=hashes,script_sha256=checksum(Path(__file__)),trainer_sha256=checksum(ROOT/"scripts/train_spectral_cdan.py")),indent=2))
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
