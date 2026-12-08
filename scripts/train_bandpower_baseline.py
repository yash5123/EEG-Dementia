"""Source-only, participant-weighted multinomial logistic regression on EEG bandpower."""
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import periodogram
from scipy.special import logsumexp, softmax

ROOT = Path(__file__).resolve().parents[1]
try:
    from scripts.eeg_signal import FS, prepare_signal, read_signal
except ImportError:
    from eeg_signal import FS, prepare_signal, read_signal

TABLES = ROOT / "baseline_inputs"
FILES = [
    Path("requirements.txt"),
    Path("scripts/train_bandpower_baseline.py"),
    Path("scripts/eeg_signal.py"),
    *[
        Path("baseline_inputs") / name
        for name in (
            "paired_windows.csv",
            "participant_folds.csv",
            "recordings.csv",
            "overlaps.csv",
            "suspect_intervals.csv",
            "input_integrity.csv",
        )
    ],
]

OUTPUTS = ROOT / "outputs"
REST, PHOTO = "ds004504", "ds006036"
CLASSES = np.array(["AD", "FTD", "HC"])
BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]


def inputs():
    keys = ["subject", "diagnosis", "dataset", "start_sample", "end_sample", "nominal_hz"]
    windows = pd.read_csv(TABLES/"paired_windows.csv", usecols=keys)
    folds = pd.read_csv(TABLES/"participant_folds.csv")
    if folds.subject.duplicated().any() or set(folds.test_fold) != set(range(1, 6)):
        raise ValueError("Invalid participant fold assignments")
    data = windows.merge(folds, on=["subject","diagnosis"], how="left", validate="many_to_one")
    if data.isna().any().any() or set(data.subject) != set(folds.subject):
        raise ValueError("Missing window metadata or unmatched fold assignments")
    counts = pd.crosstab(data.subject, data.dataset)
    if set(counts.columns) != {REST, PHOTO} or (counts[PHOTO] < 1).any() or (counts[REST] < counts[PHOTO]).any():
        raise ValueError("Insufficient paired windows for matched exposure")
    if not (data.end_sample-data.start_sample).eq(2*FS).all() or data.start_sample.min()<0:
        raise ValueError("Invalid two-second interval bounds")
    ordered = data.sort_values(["subject","dataset","start_sample"])
    prior = ordered.groupby(["subject","dataset"]).end_sample.shift()
    if (ordered.start_sample < prior).any() or not data.loc[data.dataset.eq(PHOTO),"nominal_hz"].isin([5,10,15,20]).all():
        raise ValueError("Overlapping windows or unsupported stimulation frequency")
    if set(folds.diagnosis)!=set(CLASSES) or (pd.crosstab(folds.test_fold, folds.diagnosis)==0).any().any():
        raise ValueError("Missing diagnostic class")
    return data


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_raw(data):
    inventory = pd.read_csv(TABLES/"recordings.csv").query("source=='raw'")
    pairs = data[["subject","dataset"]].drop_duplicates()
    records = pairs.merge(inventory, how="left", validate="one_to_one", on=["subject","dataset"])
    reference = pd.read_csv(TABLES/"input_integrity.csv").set_index("path").sha256_after
    hashes = {}
    for rec in records.itertuples():
        path = Path(rec.path)
        paths = [path, path.with_suffix(".fdt")] if rec.external_data else [path]
        for item in paths:
            actual = checksum(ROOT/"data"/item)
            if actual != reference.loc[item.as_posix()]:
                raise ValueError(f"Raw EEG hash mismatch: {item}")
            hashes[item.as_posix()] = actual
    return hashes


def extract(data):
    records = pd.read_csv(TABLES/"recordings.csv").query("source=='raw'").set_index(["subject","dataset"])
    overlaps = pd.read_csv(TABLES/"overlaps.csv").set_index("subject")
    flags = pd.read_csv(TABLES/"suspect_intervals.csv").query("source=='raw'")
    features = np.empty((len(data), 19*len(BANDS)))
    order = None
    for (sid, dataset), group in data.groupby(["subject","dataset"]):
        rec = records.loc[(sid,dataset)]
        _, raw, names = read_signal(rec)
        if order is None:
            order = names
        if names != order or group.end_sample.max()>raw.shape[1]:
            raise ValueError(f"Channel or interval mismatch in {sid} {dataset}")
        overlap = overlaps.loc[sid].copy()
        if overlap.classification=="candidate_only":
            for prefix in ["photo","closed"]:
                overlap[prefix+"_end_seconds"]=overlap[prefix+"_start_seconds"]
        suspect = flags[(flags.subject==sid)&(flags.dataset==dataset)]
        _, _, _, signal = prepare_signal(raw, overlap, suspect, dataset==PHOTO)
        for row in group.itertuples():
            y = signal[:,row.start_sample:row.end_sample]
            f, density = periodogram(y-y.mean(axis=0),fs=FS,window="hann",axis=1)
            powers = []
            for low, high in BANDS:
                bins = (f>=low) & ((f<=high) if high==45 else (f<high))
                powers.append(density[:,bins].sum(axis=1)*(f[1]-f[0]))
            features[row.Index] = np.log(np.maximum(np.concatenate(powers),1e-12))
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite features in eligible windows")
    return features


def fit_source(x, rows):
    weights = 1/rows.groupby("subject").subject.transform("size").to_numpy()
    mean = np.average(x,axis=0,weights=weights)
    scale = np.sqrt(np.average((x-mean)**2,axis=0,weights=weights))
    scale[scale<1e-12] = 1
    design = np.column_stack(((x-mean)/scale,np.ones(len(x))))
    truth = pd.get_dummies(pd.Categorical(rows.diagnosis,categories=CLASSES)).to_numpy(dtype=float)

    def objective(flat):
        coef = flat.reshape(design.shape[1],len(CLASSES))
        logits = design @ coef
        loss = weights @ (logsumexp(logits,axis=1)-(logits*truth).sum(axis=1))
        gradient = design.T @ ((softmax(logits,axis=1)-truth)*weights[:,None])
        gradient[:-1] += coef[:-1]
        return loss + .5*np.sum(coef[:-1]**2), gradient.ravel()

    optimum = minimize(objective,np.zeros(design.shape[1]*len(CLASSES)),jac=True,
                       method="L-BFGS-B",options={"maxiter":1000})
    if not optimum.success:
        raise RuntimeError(optimum.message)
    return mean, scale, optimum.x.reshape(design.shape[1],len(CLASSES))


def train(data, destination, record):
    x = extract(data)
    results = []
    rng = np.random.default_rng(42)
    for fold in sorted(data.test_fold.unique()):
        source = data[(data.test_fold!=fold)&(data.dataset==REST)]
        test = data[data.test_fold==fold]
        mean, scale, coef = fit_source(x[source.index],source)
        for sid, group in test.groupby("subject"):
            rest = group[group.dataset==REST].index.to_numpy()
            photo = group[group.dataset==PHOTO].index.to_numpy()
            matched = rng.choice(rest,size=len(photo),replace=False)
            for condition, indices in [("eyes_closed",rest),("photic",photo),("eyes_closed_matched",matched)]:
                logits = ((x[indices]-mean)/scale) @ coef[:-1] + coef[-1]
                probs = softmax(logits,axis=1).mean(axis=0)
                results.append(dict(subject=sid,test_fold=fold,condition=condition,
                                    diagnosis=group.diagnosis.iloc[0],prediction=CLASSES[probs.argmax()],
                                    windows=len(indices),**dict(zip(CLASSES,probs))))
    predictions = pd.DataFrame(results)
    metrics = []
    for condition, group in predictions.groupby("condition"):
        recall = group.prediction.eq(group.diagnosis).groupby(group.diagnosis).mean()
        metrics.append(dict(condition=condition,participants=len(group),balanced_accuracy=recall.mean(),
                            **{"recall_"+c:recall[c] for c in CLASSES}))
    destination = destination / record["run_id"]
    destination.mkdir(parents=True,exist_ok=False)
    predictions.to_csv(destination/"participant_predictions.csv",index=False)
    scores = pd.DataFrame(metrics)
    scores.to_csv(destination/"metrics.csv",index=False)
    (destination/"run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(scores.to_string(index=False))
    print(destination)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true",help="Extract features, fit five source-only models and evaluate.")
    parser.add_argument("--output-dir",type=Path,default=OUTPUTS/"bandpower_baseline")
    parser.add_argument("--verify-data", action="store_true", help="Verify every required raw SET/FDT against the audited hashes.")
    args = parser.parse_args()
    manifest = inputs()
    print(f"Validated {manifest.subject.nunique()} participants, {len(manifest)} windows and five folds.")
    if args.verify_data or args.train:
        raw_hashes = verify_raw(manifest)
        print(f"Verified {len(raw_hashes)} raw EEG files.")
    if args.train:
        record = dict(run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
                      python=platform.python_version(), platform=platform.platform(),
                      packages={name:version(name) for name in ("numpy","scipy","pandas")},
                      file_sha256={p.as_posix():checksum(ROOT/p) for p in FILES}, raw_sha256=raw_hashes,
                      features="CAR absolute log-bandpower per channel, 2 s Hann periodogram",
                      bands_hz=BANDS, scaler="weighted source-only", window_weight="1 / source windows per subject",
                      optimizer="L-BFGS-B", max_iterations=1000, l2_coefficient=1.0,
                      penalize_intercept=False, matched_rest_seed=42, outer_folds=5)
        train(manifest,args.output_dir,record)
