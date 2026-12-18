"""Phase 3: audit frozen features, never fine-tune or pool different encoders."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist, cdist
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, silhouette_samples
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

import train_controlled_da as phase1
import train_da_ablations as phase2
from evaluate_reverse_transfer import inventory, require
from train_source_cnn import CLASSES, OUTPUTS, REST, PHOTO, build_cache, checksum, verify_raw
from train_spectral_cdan import make_dual_model, close_memmap

RUNS = [(phase1, phase2.REFERENCE),
        (phase2, OUTPUTS / "controlled_da_ablations" / "20261218T122023957360Z_full")]
CONDITIONS = ("eyes_closed_matched", "photic_equal_rate")
COLS = list(CLASSES)


def audit(data, people):
    jobs = []
    for module, root in RUNS:
        meta = json.loads((root / "run.json").read_text())
        audit_rows = phase2.validate(data, people, meta)
        require(meta["script"] == checksum(Path(module.__file__)), "Training script changed")
        require(meta["arms"] == list(module.ARMS), "Arm mismatch")
        if module is phase1:
            original = meta
        else:
            require(meta["raw"] == original["raw"] and meta["channels"] == original["channels"]
                    and meta["reference"] == phase2.REFERENCE.name, "Run mismatch")
            pd.testing.assert_frame_equal(audit_rows, pd.read_csv(root / "split_audit.csv"))
        saved = pd.read_csv(root / "participant_predictions.csv")
        groups = saved.groupby(["arm", "fold", "seed"])
        paths = set()
        for arm in module.ARMS:
            for fold in module.FOLDS:
                ids = set(people.loc[people.test_fold == fold, "subject"])
                for seed in module.SEEDS:
                    path = root / f"{arm}_fold{fold}_seed{seed}.pt"
                    paths.add(path)
                    ref = groups.get_group((arm, fold, seed))
                    require((ref.initialization == seed*10 + fold).all() and
                            (ref.test_fold == fold).all(), "Bad checkpoint metadata")
                    for condition in CONDITIONS:
                        rows = ref[ref.condition == condition]
                        require(set(rows.subject) == ids and rows.subject.is_unique, "Bad held-out IDs")
                    jobs.append((path, arm, fold, seed, ref))
        require(paths == set(root.glob("*.pt")), "Missing or extra checkpoints")
    require(len(jobs) == 225, "Expected 225 models")
    return jobs, original, audit_rows


def load(path, arm, device):
    mode = "source_only" if arm == "source_only" else ("dann" if arm.startswith("dann") else "cdan")
    model = make_dual_model(torch, mode=mode)
    if mode == "source_only":
        del model.domain
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def extract(model, cache, rows, device):
    vectors, probs = [], []
    for start in range(0, len(rows), 64):
        x = torch.from_numpy(cache[rows.index[start:start+64].to_numpy()]).to(device)
        z = model.encode(x)
        vectors.append(z.cpu().numpy())
        probs.append(model.diagnosis(z).softmax(1).cpu().numpy())
    values = np.column_stack((np.concatenate(vectors), np.concatenate(probs))).astype(float)
    require(values.shape == (len(rows), 67) and np.isfinite(values).all(), "Invalid representation")
    frame = pd.DataFrame(values, index=rows.index)
    if rows.dataset.eq(PHOTO).all():
        frame = frame.groupby([rows.subject, rows.nominal_hz]).mean().groupby(level=0).mean()
    else:
        frame = frame.groupby(rows.subject).mean()
    return frame


def features(model, cache, data, ids, device, ref=None):
    rows = data[data.subject.isin(ids)]
    reps, error = [], 0.
    for ds, cond in zip((REST, PHOTO), CONDITIONS):
        frame = extract(model, cache, rows[rows.dataset == ds], device)
        require(set(frame.index) == set(ids), "Participant mismatch")
        values = frame.loc[ids].to_numpy()
        if ref is not None:
            old = ref[ref.condition == cond].set_index("subject").loc[ids]
            prob = values[:, 64:]
            error = max(error, float(np.abs(prob-old[COLS].to_numpy()).max()))
            require(error < 1e-4 and np.array_equal(CLASSES[prob.argmax(1)], old.prediction),
                    f"Replay mismatch {cond}: {error}")
        reps.append(values[:, :64])
    return np.vstack(reps), error


def distances(train, test):
    # Biased empirical RBF MMD squared. Bandwidth estimated on training people only.
    median = np.median(pdist(train))
    require(median > 0, "Collapsed training representation")
    kernel = np.exp(-cdist(test, test, "sqeuclidean") / (2*median**2))
    n = len(test)//2
    mmd = (kernel[:n,:n]+kernel[n:,n:]-2*kernel[:n,n:]).mean()
    delta = np.cov(test[:n].T) - np.cov(test[n:].T)
    return dict(mmd2=mmd, coral=np.square(delta).sum()/(4*test.shape[1]**2))


def analyze(train, test, y_train, y_test, ids, fields):
    n = len(y_train)
    scale = StandardScaler().fit(train)
    a, b = scale.transform(train), scale.transform(test)
    domain = LogisticRegression(alpha=1., max_iter=3000).fit(a, np.repeat([0,1], n))
    guess = domain.predict(b)
    # A fresh diagnostic probe sees only training rest, including its scaling.
    scaler = StandardScaler().fit(train[:n])
    probe = LogisticRegression(alpha=1., class_weight="balanced", max_iter=3000)
    probe.fit(scaler.transform(train[:n]), y_train)
    diagnosis = probe.predict(scaler.transform(test))
    rows = []
    for k, cond in enumerate(CONDITIONS):
        ix = slice(k*len(ids), (k+1)*len(ids))
        sil = silhouette_samples(b[ix], y_test)
        rows.append(pd.DataFrame(dict(**fields, subject=ids, condition=cond, diagnosis=y_test,
                                      probe=diagnosis[ix], domain=k, predicted_domain=guess[ix],
                                      silhouette=sil)))
    return pd.concat(rows), dict(**fields, **distances(a,b)), (a,b)


def plot(examples, out, method):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if method == "UMAP":
        from umap import UMAP
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    coords = []
    colors = dict(AD="#bc4333", FTD="#6051a8", HC="#007970")
    for ax, (arm, (train, test, rows)) in zip(axes.flat, examples.items()):
        reducer = PCA(n_components=2, svd_solver="full") if method == "PCA" else UMAP(
            n_neighbors=15, min_dist=0.1, random_state=42, transform_seed=42, n_jobs=1)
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
    require(len(metrics)==45 and not metrics.isna().any().any(), "Missing metrics")
    metrics.to_csv(out/"metrics.csv",index=False)
    summary = metrics.drop(columns="seed").groupby("arm").agg(["mean","std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(out/"summary.csv")
    print(summary[["domain_ba_mean","rest_probe_ba_mean","photic_probe_ba_mean","mmd2_mean"]].to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Analyze all 225 checkpoints")
    parser.add_argument("--device", choices=["cuda","cpu"], default="cuda")
    parser.add_argument("--skip-umap", action="store_true")
    args = parser.parse_args()
    data, people, _ = inventory()
    jobs, meta, audit_rows = audit(data, people)
    print("Verified both manifests and 225 checkpoint paths. Checking EEG hashes.", flush=True)
    require(verify_raw(data)==meta["raw"], "EEG hashes changed")
    if not args.run:
        for path, arm, *_ in jobs:
            load(path, arm, "cpu")
        print("All 225 state dictionaries loaded. Use --run for feature analysis.")
        return
    device = torch.device(args.device)
    require(device.type=="cpu" or torch.cuda.is_available(), "CUDA unavailable")
    out = OUTPUTS/"domain_alignment"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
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
                    print(f"{i}/225 checkpoints replayed",flush=True)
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
