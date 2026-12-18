"""Phase 6B: audit frozen features, never fine-tune or pool different encoders."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch



from sklearn.metrics import balanced_accuracy_score, silhouette_samples
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

import train_controlled_da as phase1
import train_da_ablations as phase2
from evaluate_reverse_transfer import inventory, require
from train_source_cnn import CLASSES, OUTPUTS, REST, PHOTO, build_cache, checksum, verify_raw
from train_spectral_cdan import close_memmap

RUNS = [(phase1, phase2.REFERENCE),
        (phase2, OUTPUTS / "controlled_da_ablations" / "20261218T122023957360Z_full")]
CONDITIONS = ("eyes_closed_matched", "photic_equal_rate")
COLS = list(CLASSES)



import train_controlled_distillation as distill
import analyze_domain_alignment as original
from phase4_statistics import ARMS as BASE_ARMS

D = OUTPUTS / "controlled_distillation/20261218T140337076493Z_full"
RUNS.append((distill, D))
ARMS = BASE_ARMS + list(distill.ARMS)
features, analyze = original.features, original.analyze


def check_teachers(people):
    saved = pd.read_csv(D/"teacher_targets.csv")
    require(len(saved)==1460,"Teacher row count")
    for fold in phase1.FOLDS:
        fit = set(people.loc[people.test_fold!=fold,"subject"])
        for seed in phase1.SEEDS:
            rows = saved[(saved.fold==fold)&(saved.seed==seed)]
            require(rows.subject.is_unique and set(rows.subject)==fit and
                    rows.initialization.eq(seed*10+fold+50000).all(),"Teacher split violation")
            p = rows[COLS].to_numpy()
            require((p>=0).all() and np.allclose(p.sum(1),1),"Invalid teacher probabilities")


def audit(data, people):
    jobs, meta, audit_rows = original.audit(data,people)
    cfg = json.loads((D/"run.json").read_text())
    require(cfg["script"]==checksum(Path(distill.__file__)) and cfg["shared_teacher"]
            and cfg["teacher_epochs"]==8 and cfg["teacher_seed_offset"]==50000
            and cfg["domain_weight"]==0 and cfg["arms"]==list(distill.ARMS)
            and cfg["reference"]==phase2.REFERENCE.name and cfg["channels"]==meta["channels"]
            and cfg["raw"]==meta["raw"],"Phase 6 provenance")
    # Distillation has no domain head. Validate shared settings separately.
    phase2.validate(data,people,meta)
    for key in ("status","mode","epochs","seeds","folds","batch","draws_per_person",
                "lr","weight_decay","label_smoothing"):
        require(cfg[key]==meta[key],key)
    for name in ("windows.csv","participant_folds.csv"):
        require(checksum(D/name)==checksum(phase2.REFERENCE/name),name)
    pd.testing.assert_frame_equal(audit_rows.assign(teacher_rest_fit=audit_rows.source_train),
                                  pd.read_csv(D/"split_audit.csv"))
    check_teachers(people)
    refs=pd.read_csv(D/"participant_predictions.csv")
    require(len(refs)==2190,"Phase 6 predictions")
    paths=set()
    for arm in distill.ARMS:
        for fold in phase1.FOLDS:
            ids=set(people.loc[people.test_fold==fold,"subject"])
            for seed in phase1.SEEDS:
                path=D/f"{arm}_fold{fold}_seed{seed}.pt"
                paths.add(path)
                ref=refs[(refs.arm==arm)&(refs.fold==fold)&(refs.seed==seed)]
                require(ref.initialization.eq(seed*10+fold).all() and ref.test_fold.eq(fold).all(),"Bad fold")
                for cond in (*CONDITIONS,"eyes_closed"):
                    rows=ref[ref.condition==cond]
                    require(rows.subject.is_unique and set(rows.subject)==ids,"Bad held-out subjects")
                jobs.append((path,arm,fold,seed,ref))
    require(paths==set(D.glob("*.pt")) and len(jobs)==275,"Wrong model count")
    return jobs,meta,audit_rows


def load(path,arm,device):
    return original.load(path,"source_only" if arm in distill.ARMS else arm,device)


def plot(examples, out, method):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if method == "UMAP":
        from umap import UMAP
    fig, axes = plt.subplots(4, 3, figsize=(12, 13))
    axes.flat[-1].axis("off")
    coords = []
    colors = dict(AD="#bc4333", FTD="#6051a8", HC="#007970")
    for ax, (arm, (train, test, rows)) in zip(axes.flat, examples.items()):
        reducer = PCA(n_components=2, svd_solver="full") if method == "PCA" else UMAP(
            compatibility_layout=True, n_neighbors=15, min_dist=0.1, random_state=42, transform_seed=42, n_jobs=1)
        xy = reducer.fit(train).transform(test)
        require(np.isfinite(xy).all(), "Invalid projection")
        coords.append(rows.assign(x=xy[:,0], y=xy[:,1]))
        for k, marker in enumerate(("o", "^")):
            for c, color in colors.items():
                mask = ((rows.domain == k) & (rows.diagnosis == c)).to_numpy()
                ax.scatter(*xy[mask].T, c=color, marker=marker, s=42, edgecolors="white", linewidths=.4)
        ax.set_title(arm.replace("_"," ").upper(), fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [Line2D([],[],marker="s",ls="",color=v,label=k) for k,v in colors.items()]
    handles += [Line2D([],[],marker=m,ls="",color="black",label=c)
                for m,c in zip(("o","^"),("Matched rest","Photic"))]
    fig.legend(handles=handles, loc="lower center", ncol=5)
    fig.suptitle(f"{method} | Held-out participants, fold 1, seed 42 | Axes fitted separately per model")
    fig.tight_layout(rect=(0,.05,1,.97))
    fig.savefig(out/f"{method}.pdf")
    plt.close(fig)
    pd.concat(coords).to_csv(out/f"{method}_coordinates.csv", index=False)


def report(rows, gaps, out):
    keys = ["arm","seed"]
    scores = []
    for (arm, seed), group in rows.groupby(keys):
        require(len(group)==146 and not group.duplicated(["subject","condition"]).any(), "OOF mismatch")
        score = dict(arm=arm, seed=seed,
                     domain_ba=balanced_accuracy_score(group.domain, group.predicted_domain))
        for name, cond in zip(("rest","photic"), CONDITIONS):
            part = group[group.condition==cond]
            score[name+"_probe_ba"] = balanced_accuracy_score(part.diagnosis, part.probe)
            score[name+"_silhouette"] = part.silhouette.mean()
            for c in CLASSES:
                cls = part[part.diagnosis==c]
                score[name+"_recall_"+c] = (cls.probe==c).mean()
                score[name+"_silhouette_"+c] = cls.silhouette.mean()
        scores.append(score)
    metrics = pd.DataFrame(scores).merge(gaps.groupby(keys)[["mmd2","coral"]].mean().reset_index(),
                                         on=keys, validate="one_to_one")
    require(len(metrics)==55 and not metrics.isna().any().any(), "Missing metrics")
    metrics.to_csv(out/"metrics.csv",index=False)
    summary = metrics.drop(columns="seed").groupby("arm").agg(["mean","std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(out/"summary.csv")
    print(summary[["domain_ba_mean","rest_probe_ba_mean","photic_probe_ba_mean","mmd2_mean"]].to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Analyze all 275 checkpoints")
    parser.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    parser.add_argument("--skip-umap", action="store_true")
    args = parser.parse_args()
    data, people, _ = inventory()
    jobs, meta, audit_rows = audit(data, people)
    print("Verified all manifests and 275 checkpoint paths. Checking EEG hashes.", flush=True)
    require(verify_raw(data)==meta["raw"], "EEG hashes changed")
    if not args.run:
        for path, arm, *_ in jobs:
            load(path, arm, "cpu")
        print("All 275 state dictionaries loaded. Use --run for feature analysis.")
        return
    device = torch.device(args.device)
    require(device.type=="cpu" or torch.cuda.is_available(), "CUDA unavailable")
    out = OUTPUTS/"phase6b_alignment"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print(out, flush=True)
    config = dict(status="running", runs=[p.name for _,p in RUNS], script=checksum(Path(__file__)),
                  device=str(device), torch=torch.__version__, umap=not args.skip_umap)
    manifest = out/"run.json"
    manifest.write_text(json.dumps(config,indent=2))
    audit_rows.rename(columns={"source_train":"rest_fit","unlabeled_target_train":"domain_probe_photic_fit"}).to_csv(out/"split_audit.csv",index=False)
    data = data[data.matched | data.dataset.eq(PHOTO)].reset_index(drop=True)
    require(len(data)==510, "Expected matched windows")
    people = people.set_index("subject").sort_index()
    results, gaps, examples = [], [], {}
    with TemporaryDirectory(dir=out) as tmp:
        cache, channels = build_cache(data, Path(tmp)/"windows.bin")
        try:
            require(list(channels)==meta["channels"], "Channels changed")
            for i,(path,arm,fold,seed,ref) in enumerate(jobs,1):
                train_ids = people.index[people.test_fold!=fold].tolist()
                test_ids = people.index[people.test_fold==fold].tolist()
                require(set(train_ids).isdisjoint(test_ids), "Participant leak")
                model = load(path, arm, device)
                train,_ = features(model, cache, data, train_ids, device)
                test,err = features(model, cache, data, test_ids, device, ref)
                fields = dict(arm=arm, seed=seed, fold=fold)
                rows, gap, pair = analyze(train, test, people.loc[train_ids,"diagnosis"].to_numpy(),
                                          people.loc[test_ids,"diagnosis"].to_numpy(), test_ids, fields)
                results.append(rows)
                gaps.append(dict(**gap, replay_max_error=err, sha256=checksum(path)))
                if fold==1 and seed==42:
                    examples[arm] = (*pair, rows)
                if i%25==0:
                    print(f"{i}/275 checkpoints replayed",flush=True)
        finally:
            close_memmap(cache)
    rows, gaps = pd.concat(results,ignore_index=True), pd.DataFrame(gaps)
    rows.to_csv(out/"heldout_probes.csv",index=False)
    gaps.to_csv(out/"fold_alignment.csv",index=False)
    report(rows,gaps,out)
    plot(examples,out,"PCA")
    if not args.skip_umap:
        plot(examples,out,"UMAP")
    manifest.write_text(json.dumps(dict(config,status="complete"),indent=2))
    print("Completed",out)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
