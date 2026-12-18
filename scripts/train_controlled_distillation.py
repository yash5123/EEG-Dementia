"""Phase 6: paired versus EMG-robust students with shared fold-local rest teachers."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import train_controlled_da as base
from train_da_ablations import REFERENCE, validate
from evaluate_reverse_transfer import inventory, require
from train_source_cnn import (BATCH, CLASSES, OUTPUTS, PER_PERSON, PHOTO, REST,
                              build_cache, checksum, class_weights, verify_raw)
from train_spectral_cdan import (augment_eeg, close_memmap, make_dual_model,
                                 predict_models, sample_per_person)
from run_emg_robust_distillation import augment_lateral_emg, build_lateral_profile

ARMS = ("paired", "emg_robust")
TEACHER_EPOCHS = 8


class TrainingCache:
    """Reject accidental indexing outside the fit partition, including negative indices."""
    def __init__(self, cache, allowed):
        self.cache = cache
        self.allowed = np.zeros(len(cache), dtype=bool)
        self.allowed[allowed] = True

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, ids):
        ids = np.asarray(ids)
        require(ids.dtype.kind in "iu" and (ids >= 0).all() and (ids < len(self)).all()
                and self.allowed[ids].all(), "Forbidden training window")
        return self.cache[ids]


def partition(data, fold):
    src, tgt, test = base.split(data, fold)
    require(list(tgt.columns)==["subject"] and set(src.subject)==set(tgt.subject),
            "Invalid target metadata")
    require(src.index.is_unique and tgt.index.is_unique and src.index.intersection(tgt.index).empty,
            "Duplicate training windows")
    require(data.loc[src.index,"dataset"].eq(REST).all() and data.loc[tgt.index,"dataset"].eq(PHOTO).all(),
            "Domain mismatch")
    return src.assign(test_fold=data.loc[src.index,"test_fold"]), tgt, test


def teach(cache, src, tgt, init, epochs, device):
    rest = TrainingCache(cache, src.index)
    model, hist = base.train(rest, src, None, "source_only", init+50000, epochs, device)
    # Frozen in-sample teacher sees only fitting participants' rest. No test person contributes.
    pred,_ = predict_models(torch, [model], rest, src, device)
    by_id = pred.set_index("subject")[list(CLASSES)]
    require(by_id.index.is_unique and set(by_id.index)==set(tgt.subject), "Missing teacher")
    values = by_id.loc[tgt.subject].to_numpy(dtype=np.float32)
    require(np.isfinite(values).all() and (values>=0).all() and
            np.allclose(values.sum(1),1), "Invalid teacher probabilities")
    soft = np.full((len(cache),len(CLASSES)),np.nan,dtype=np.float32)
    soft[tgt.index] = values
    return soft, hist, by_id.reset_index()


def student(cache, src, tgt, soft, init, epochs, device, arm, prior):
    require(arm in ARMS and list(tgt.columns)==["subject"], "Unexpected arm or target label")
    require(np.array_equal(np.flatnonzero(np.isfinite(soft).all(1)),np.sort(tgt.index)),
            "Soft targets outside fitting photic windows")
    rest, photo = TrainingCache(cache,src.index), TrainingCache(cache,tgt.index)
    labels = np.full(len(cache),-1,dtype=np.int64)
    labels[src.index] = pd.Categorical(src.diagnosis,categories=CLASSES).codes
    require((labels[src.index]>=0).all() and (labels[tgt.index]==-1).all(),"Invalid labels")
    torch.manual_seed(init)
    model = make_dual_model(torch,mode="source_only")
    del model.domain
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=5e-5)
    weight = class_weights(torch,src,device,True)
    source_groups = [g.index.to_numpy() for _,g in src.groupby("subject")]
    target_groups = [g.index.to_numpy() for _,g in tgt.groupby("subject")]
    rng, trng = np.random.default_rng(init), np.random.default_rng(init+10000)
    robust = arm=="emg_robust"
    history = []
    for epoch in range(epochs):
        a = sample_per_person(source_groups,rng,PER_PERSON)
        b = sample_per_person(target_groups,trng,PER_PERSON)
        require(len(a)==len(b),"Unbalanced draws")
        totals = torch.zeros(3,device=device)
        for step,start in enumerate(range(0,len(a),BATCH)):
            stream = init*100000 + epoch*((len(a)+BATCH-1)//BATCH) + step
            if device.type=="cuda":
                torch.cuda.manual_seed(stream)
            else:
                torch.manual_seed(stream)
            i,j = a[start:start+BATCH],b[start:start+BATCH]
            x = torch.from_numpy(rest[i]).to(device)
            y = torch.from_numpy(labels[i]).to(device)
            opt.zero_grad(set_to_none=True)
            z = model.encode(augment_eeg(torch,x))
            logits = model.diagnosis(z)
            ce = F.cross_entropy(logits,y,weight=weight,label_smoothing=.05)
            xt = augment_eeg(torch,torch.from_numpy(photo[j]).to(device))
            consistency = ce.new_zeros(())
            if robust:
                xt = augment_lateral_emg(torch,xt,prior,mode="jitter",p=.60)
                view = augment_lateral_emg(torch,augment_eeg(torch,x),prior,mode="add",p=.65)
                ze = model.encode(view)
                perturbed = model.diagnosis(ze)
                ce = .5*(ce+F.cross_entropy(perturbed,y,weight=weight,label_smoothing=.05))
                clean, noisy = logits.log_softmax(1), perturbed.log_softmax(1)
                sym = .5*(F.kl_div(clean,noisy.detach().exp(),reduction="batchmean")+
                          F.kl_div(noisy,clean.detach().exp(),reduction="batchmean"))
                consistency = sym+.25*(1-F.cosine_similarity(z,ze,dim=1)).mean()
            distill = F.kl_div(model(xt).log_softmax(1),torch.from_numpy(soft[j]).to(device),
                               reduction="batchmean")
            (ce + distill + .5*consistency).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            totals += torch.stack([ce,distill,consistency]).detach()*len(i)
        schedule.step()
        c,d,k = (totals/len(a)).tolist()
        history.append(dict(epoch=epoch+1,source_loss=c,distillation_kl=d,consistency_loss=k))
    return model,history

def report(pred, out, smoke):
    keys = ["arm", "condition", "seed"]
    scores = []
    for key, g in pred.groupby(keys):
        require(g.subject.is_unique and (smoke or len(g) == 73), "Invalid OOF coverage")
        row = dict(zip(keys, key))
        row["accuracy"] = (g.prediction == g.diagnosis).mean()
        row["participants"] = len(g)
        for c in CLASSES:
            actual, guessed = g.diagnosis == c, g.prediction == c
            tp = (actual & guessed).sum()
            row["precision_"+c] = tp / max(1, guessed.sum())
            row["recall_"+c] = tp / actual.sum()
            row["f1_"+c] = 2 * tp / (actual.sum() + guessed.sum())
        for metric in ("precision", "recall", "f1"):
            row["macro_"+metric] = np.mean([row[metric+"_"+c] for c in CLASSES])
        row["balanced_accuracy"] = row["macro_recall"]
        scores.append(row)
    metrics = pd.DataFrame(scores)
    require(len(metrics) == (6 if smoke else 30), "Incomplete run")
    pred.to_csv(out/"participant_predictions.csv", index=False)
    metrics.to_csv(out/"metrics.csv", index=False)
    summary = metrics.drop(columns=["seed", "participants"]).groupby(keys[:2]).agg(["mean","std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(out/"summary.csv")
    print(summary[["balanced_accuracy_mean", "balanced_accuracy_std", "macro_f1_mean"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train",action="store_true")
    group.add_argument("--smoke",action="store_true")
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    args = parser.parse_args()
    data,people,_ = inventory()
    reference = json.loads((REFERENCE/"run.json").read_text())
    require(reference["script"]==checksum(Path(base.__file__)),"Phase 1 trainer changed")
    audit = validate(data,people,reference)
    for fold in base.FOLDS:
        partition(data,fold)
    print("Verified 73 participants, five disjoint folds, 24829 rest and 255 photic windows.")
    if not (args.train or args.smoke):
        return
    device = torch.device(args.device)
    require(device.type=="cpu" or torch.cuda.is_available(),"CUDA unavailable")
    seeds = base.SEEDS[:1] if args.smoke else base.SEEDS
    folds = [1] if args.smoke else list(base.FOLDS)
    epochs = 1 if args.smoke else base.EPOCHS
    teacher_epochs = 1 if args.smoke else TEACHER_EPOCHS
    mode = "smoke" if args.smoke else "full"
    out = OUTPUTS/"controlled_distillation"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_")+mode)
    out.mkdir(parents=True)
    print(out,flush=True)
    raw = verify_raw(data)
    require(raw==reference["raw"],"EEG changed")
    print(f"Verified {len(raw)} files. Preparing EEG.",flush=True)
    audit.assign(teacher_rest_fit=audit.source_train).to_csv(out/"split_audit.csv",index=False)
    data.to_csv(out/"windows.csv",index=False)
    people.to_csv(out/"participant_folds.csv",index=False)
    config = dict(reference,status="running",mode=mode,reference=REFERENCE.name,arms=ARMS,
                  seeds=seeds,folds=folds,epochs=epochs,teacher_epochs=teacher_epochs,
                  teacher_seed_offset=50000,shared_teacher=True,domain_weight=0.,
                  distillation_weight=1.,consistency_weight=.5,script=checksum(Path(__file__)),
                  torch=torch.__version__,device=torch.cuda.get_device_name() if device.type=="cuda" else "cpu")
    manifest = out/"run.json"
    manifest.write_text(json.dumps(config,indent=2))
    histories,teachers,outputs,timings = [],[],[],[]
    with TemporaryDirectory(dir=out) as tmp:
        cache,channels = build_cache(data,Path(tmp)/"windows.bin")
        try:
            require(list(channels)==reference["channels"],"Channel mismatch")
            prior = build_lateral_profile(torch,channels,device)
            require((prior>=.5).sum().item()==8,"Unexpected lateral channels")
            for fold in folds:
                src,tgt,test = partition(data,fold)
                for seed in seeds:
                    init = seed*10+fold
                    fields = dict(seed=seed,fold=fold,initialization=init)
                    start = perf_counter()
                    soft,h,table = teach(cache,src,tgt,init,teacher_epochs,device)
                    timings.append(dict(arm="teacher",fold=fold,seed=seed,seconds=perf_counter()-start))
                    teachers.append(table.assign(fold=fold,seed=seed,initialization=init+50000))
                    histories.extend(dict(**r,arm="teacher",fold=fold,seed=seed,initialization=init+50000) for r in h)
                    for arm in ARMS:
                        start = perf_counter()
                        model,h = student(cache,src,tgt,soft,init,epochs,device,arm,prior)
                        name = f"{arm}_fold{fold}_seed{seed}"
                        torch.save(model.state_dict(),out/(name+".pt"))
                        histories.extend(dict(**r,arm=arm,**fields) for r in h)
                        pred = base.evaluate(model,cache,test,device).assign(arm=arm,**fields)
                        outputs.append(pred)
                        elapsed = perf_counter()-start
                        timings.append(dict(arm=arm,fold=fold,seed=seed,seconds=elapsed))
                        print(f"[{len(outputs)}/{2*len(folds)*len(seeds)}] {name} complete in {elapsed:.1f}s",flush=True)
                        del model
        finally:
            close_memmap(cache)
    pd.DataFrame(histories).to_csv(out/"history.csv",index=False)
    pd.concat(teachers).to_csv(out/"teacher_targets.csv",index=False)
    pd.DataFrame(timings).to_csv(out/"timings.csv",index=False)
    report(pd.concat(outputs,ignore_index=True),out,args.smoke)
    manifest.write_text(json.dumps(dict(config,status="complete"),indent=2))
    print("Completed",out)


if __name__=="__main__":
    main()
