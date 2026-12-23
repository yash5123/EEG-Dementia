"""Aggregate the local experiment archive. No individual votes are written."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase6b_statistics import A, B, C, D, ROOT, OUT, CLASSES, SEEDS, check

RESULTS = ROOT / "results"
STATS = OUT / "phase6b_statistics/20261218T144253478053Z"
EFF = OUT / "phase6b_efficiency/20261218T144217043061Z"
CELLS = [f"true_{a}_pred_{b}" for a in CLASSES for b in CLASSES]
LABELS = {"model","arm","condition","method","layout","aggregation","reference","metric",
          "endpoint","comparison","device","experiment","run","variant","protocol","left","right",
          "feature_kind","diagnosis","type","feature","test"}


def save(frame, dest):
    # Export group statistics only. Reject unexpected text, identifiers and paths.
    check(len(frame)>0 and frame.columns.is_unique, dest.name)
    check(not set(frame) & {"subject","participant_id","blind_id","path","prediction","sha256"}, dest.name)
    for name, col in frame.items():
        if dest.name in {"artifacts_by_group.csv","artifact_contrasts.csv"} and name in {
                "blink_140uv","muscle_rms","muscle_any","raw_step_drift","low_cov_le4s",
                "miss_rate_or_med","hit_rate_or_med"}:
            check(col.str.fullmatch(r"\d+/\d+(?: \([\d.]+%\))?|med [-.\d]+ \[IQR [-.\d]+\]").all(), name)
        elif name in LABELS:
            values = col.dropna().astype(str)
            check(values.str.fullmatch(r"[-A-Za-z0-9_.,: ()+=>%]+").all()
                  and not values.str.contains(r"(?i)sub[-_]?\d|@|[\\/]").any(), (dest.name,name))
        else:
            check(pd.api.types.is_numeric_dtype(col), (dest.name,name))
    dest.parent.mkdir(exist_ok=True, parents=True)
    frame.to_csv(dest, index=False, lineterminator="\n", float_format="%.15g")


def measure(group):
    check(group.subject.is_unique and len(group)>=20, "Not one vote per person")
    check(set(group.diagnosis)==set(CLASSES) and set(group.prediction)<=set(CLASSES), "Unexpected class")
    matrix = pd.crosstab(group.diagnosis, group.prediction).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    m = matrix.to_numpy()
    tp = np.diag(m)
    p = tp / np.maximum(m.sum(0),1)
    r = tp / m.sum(1)
    f = 2*tp / (m.sum(0)+m.sum(1))
    row = dict(participants=len(group), correct=int(tp.sum()), accuracy=tp.sum()/len(group),
               balanced_accuracy=r.mean(), macro_precision=p.mean(), macro_recall=r.mean(), macro_f1=f.mean())
    for name, v in (("precision",p),("recall",r),("f1",f)):
        row.update({name+"_"+k:x for k,x in zip(CLASSES,v)})
    return {**row, **dict(zip(CELLS, m.ravel()))}


def controlled(paths, dest):
    keys = ["arm","condition","seed"]
    data = pd.concat([pd.read_csv(p/"participant_predictions.csv") for p in paths])
    rows = [{**dict(zip(keys,k)), **measure(g)} for k,g in data.groupby(keys)]
    scores = pd.DataFrame(rows)
    ref = pd.concat([pd.read_csv(p/"metrics.csv") for p in paths]).set_index(keys).sort_index()
    pd.testing.assert_frame_equal(scores.set_index(keys)[ref.columns],ref,check_dtype=False,atol=1e-12,rtol=0)
    check(len(scores)==len(data.arm.unique())*15 and set(data.seed)==set(SEEDS), "Missing seeds")
    save(scores[keys+CELLS],dest/"confusion.csv")
    save(scores.drop(columns=CELLS),dest/"by_seed.csv")
    pooled = scores.drop(columns=CELLS+["seed"]).groupby(keys[:2]).agg(["mean","std"])
    pooled.columns = ["_".join(k) for k in pooled.columns]
    save(pooled.reset_index(), dest/"summary.csv")


def extra_predictions():
    names = ["participant_predictions.csv","frozen_participant_predictions.csv","resting_stack_predictions.csv",
             "fir_pass_predictions.csv","reference_outer_eyes_closed_predictions.csv"]
    paths = [p for name in names for p in RESULTS.rglob(name) if p.relative_to(RESULTS).parts[0] != "aggregate"]
    paths += list(OUT.glob("resting*/*_full/**/participant_predictions.csv"))
    for path in sorted(paths):
        root, exp, *dirs, filename = path.relative_to(ROOT).parts
        run = ".".join(dirs) or "default"
        if filename != names[0]:
            run += "." + filename.split("_predictions")[0]
        data = pd.read_csv(path)
        if exp == "resting_riemann":
            data = data.drop(columns="selected_model").melt(
                id_vars=["subject","diagnosis","test_fold"], var_name="method", value_name="prediction")
        if exp == "resting_hierarchy":
            data = data.melt(id_vars=["subject","diagnosis","test_fold"],value_vars=["flat","hierarchy"],
                             var_name="arm",value_name="prediction")
        if exp == "resting_connectivity":
            data = data.drop(columns="model")  # per-fold duration selection belongs to the nested arm
        if "condition" not in data:
            data["condition"] = "eyes_closed" if exp.startswith("resting") else "photic"
        keys = [k for k in ["condition","arm","method","layout","model","aggregation","split_id","split_seed"] if k in data]
        for key,g in data.groupby(keys,dropna=False):
            info = dict(zip(keys,key))
            condition = info.pop("condition")
            variant = ".".join(str(v) for v in info.values()) or "default"
            protocol = "loso" if exp.startswith("loso") or "loso" in dirs else "five_fold"
            if exp == "multisplit_paired_distill":
                protocol = "repeated_five_fold"
            if exp == "resting_stack_and_binary":
                protocol = "exploratory_cross_fold_dependency"
            yield dict(experiment=exp, run=run, protocol=protocol, variant=variant,
                       condition=condition, **measure(g))
    original, = (RESULTS/"spectral_paired_distill_matchedval_packed_emg_robust").glob("*_full/participant_predictions.csv")
    key = ["subject","diagnosis","test_fold","condition"]
    base = pd.read_csv(original).set_index(key)[CLASSES].sort_index()
    for duration in ("strict","standard"):
        alt, = (RESULTS/"recovery_emg_1600ms").glob("*_full/"+duration+"/participant_predictions.csv")
        short = pd.read_csv(alt).set_index(key)[CLASSES].sort_index()
        check(base.index.is_unique and base.index.equals(short.index), "Blend mismatch")
        votes = (base+short).idxmax(axis=1).rename("prediction").reset_index()
        for condition,g in votes.groupby("condition"):
            yield dict(experiment="duration_blend",run="fixed_half",protocol="exploratory_five_fold",
                       variant="original_"+duration, condition=condition, **measure(g))


def comparisons():
    paths = list(RESULTS.rglob("comparisons.json")) + list(RESULTS.rglob("comparisons.csv"))
    paths += list(RESULTS.rglob("paired_comparisons.csv")) + list(OUT.glob("resting*/*_full/**/comparisons.csv"))
    def walk(d, name):
        if not isinstance(d,dict):
            return
        if "balanced_accuracy_gain" in d and "ci95_low" in d:
            yield dict(comparison=name,**d)
        else:
            for k,v in d.items():
                yield from walk(v,(name+"."+k).lstrip("."))
    for path in sorted(paths):
        _, exp,*dirs,filename = path.relative_to(ROOT).parts
        if exp == "aggregate":
            continue
        rows = (walk(json.loads(path.read_text()),"") if path.suffix==".json"
                else pd.read_csv(path).to_dict("records"))
        for row in rows:
            label = row.get("comparison") or row["left"]+" vs "+row["right"]
            yield dict(experiment=exp,run=".".join(dirs) or "default",
                       comparison=(row["model"]+"." if "model" in row else "")+label,
                       delta=row.get("gain",row.get("balanced_accuracy_gain")),
                       low=row.get("low",row.get("ci95_low")),high=row.get("high",row.get("ci95_high")),
                       corrected=row["corrected"],lost=row.get("lost",row.get("newly_incorrect")))


def export(dest):
    controlled([A,B,D],dest/"controlled")
    runs = [json.loads((path/"run.json").read_text()) for path in (A,B,D)]
    keys = ["batch","draws_per_person","epochs","lr","weight_decay","label_smoothing"]
    configs = []
    for run in runs:
        for arm in run["arms"]:
            entropy,coral,im = run.get("options",{}).get(arm,(False,False,False))
            configs.append(dict(arm=arm,**{k:run[k] for k in keys},
                domain_loss_weight=0 if arm=="source_only" else run["domain_weight"],
                gradient_reversal=int(arm not in {"source_only","dann_lambda0","paired","emg_robust"}),
                entropy_weighting=int(entropy),coral_weight=run["coral_weight"] if coral else 0,
                im_weight=run["im_weight"] if im else 0,teacher_epochs=run.get("teacher_epochs",0),
                distillation_weight=run.get("distillation_weight",0),
                consistency_weight=run["consistency_weight"] if arm=="emg_robust" else 0))
    save(pd.DataFrame(configs),dest/"controlled/settings.csv")
    history = pd.concat([pd.read_csv(p/"history.csv") for p in (A,B,D)])
    losses = ["diagnosis_loss","domain_loss","coral_loss","im_loss","source_loss",
              "distillation_kl","consistency_loss"]
    groups = history.groupby(["arm","epoch"])
    check(groups.size().eq(25).all(), "Incomplete loss history")
    save(groups[losses].mean().reset_index(),dest/"controlled/training_curves.csv")
    sensitivity, = (OUT/"controlled_da_overlap_excluded").glob("*_full")
    controlled([sensitivity],dest/"overlap_excluded")
    save(pd.read_csv(sensitivity/"comparison_vs_orig.csv"),dest/"overlap_excluded/comparison.csv")
    for name in ["contrasts","scores","alignment_sensitivity"]:
        save(pd.read_csv(STATS/(name+".csv")),dest/"statistics"/(name+".csv"))
    save(pd.read_csv(C/"metrics.csv"),dest/"alignment/by_seed.csv")
    save(pd.read_csv(C/"summary.csv"),dest/"alignment/summary.csv")
    save(pd.read_csv(C/"fold_alignment.csv").drop(columns="sha256"),dest/"alignment/by_fold.csv")
    for name in ["efficiency","archived_distillation_seconds"]:
        save(pd.read_csv(EFF/(name+".csv")),dest/"compute"/(name+".csv"))
    replay = pd.read_csv(RESULTS/"phase7/replay.csv")
    save(replay.groupby(["arm","device"],as_index=False).agg(
        checkpoints=("fold","size"), max_probability_error=("max_probability_error","max"),
        changed_labels=("changed_labels","sum")),dest/"compute/replay.csv")
    for glob,name in [
        ("efficiency/*/efficiency.csv","refit_efficiency"),
        ("photic_equal_rate/all_models_summary.csv","photic_pooling"),
        ("photic_equal_rate/frequency_metrics.csv","flash_rates"),
        ("photic_coverage/frozen_evaluation/paired_differences.csv","packing_contrasts"),
        ("multisplit_paired_distill/*/fold_metrics.csv","split_folds"),
        ("resting_stack_and_binary/binary_and_multiclass_benchmarks.csv","exploratory_binary"),
        ("loso_comparison/*/binary_and_multiclass_benchmarks.csv","loso_binary"),
        ("photic_ica_pilot/signal_cleaning_summary.csv","ica_quality"),
        ("photic_ica_pilot/ica_linear_bandpower_check.csv","ica_bandpower"),
        ("photic_ica_pilot/ssvep_driving_preservation.csv","ica_response"),
        ("multisplit_paired_distill/*/split_metrics.csv","split_sensitivity"),
        ("photic_blinded_audit/diagnosis_artifact_summary.csv","artifacts_by_group"),
        ("photic_blinded_audit/artifact_vs_outcome_stats.csv","artifact_contrasts")]:
        p, = RESULTS.glob(glob)
        save(pd.read_csv(p),dest/"additional"/(name+".csv"))
    scores = pd.DataFrame(extra_predictions())
    save(scores,dest/"additional/classification.csv")
    save(pd.DataFrame(comparisons()),dest/"additional/contrasts.csv")
    print("Additional classification rows:",len(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT/"aggregate_export")
    args = parser.parse_args()
    export(args.output)
