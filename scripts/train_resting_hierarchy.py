"""Compare a fixed two-stage resting EEG classifier with flat bandpower in five folds and LOSO."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import train_resting_bandpower as bp
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import expit

from analyze_emg_complementarity import delta, digest, require

OUT = bp.OUTPUTS / "resting_hierarchy"
CLASSES = bp.C
FLAT = ["flat_" + c for c in CLASSES]


def binary_fit(x, rows, positive):
    """Fit the logit difference of a symmetric two-column L2 softmax."""
    weights = 1 / rows.groupby("subject").subject.transform("size").to_numpy()
    y = np.asarray(positive, dtype=float)
    require(len(x) == len(rows) == len(y) and set(y) == {0, 1}, "Invalid binary training set")
    mean = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weights))
    scale[scale < 1e-12] = 1
    design = np.column_stack(((x - mean) / scale, np.ones(len(x))))

    def objective(theta):
        logits = design @ theta
        # The two coefficient vectors are -theta/2 and theta/2. The intercept is unpenalized.
        loss = weights @ (np.logaddexp(0, logits) - y * logits) + 0.25 * (theta[:-1] @ theta[:-1])
        grad = design.T @ (weights * (expit(logits) - y))
        grad[:-1] += 0.5 * theta[:-1]
        return loss, grad

    fit = minimize(
        objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 1000}
    )
    require(fit.success and np.isfinite(fit.x).all(), str(fit.message))
    return mean, scale, np.column_stack((-fit.x / 2, fit.x / 2))


def fit_models(x, train):
    patients = train.diagnosis.ne("HC").to_numpy()
    cases = train.loc[patients]
    require(set(train.diagnosis) == set(CLASSES) and set(cases.diagnosis) == {"AD", "FTD"}, "Missing class")
    return {
        "flat": bp.fit_source(x, train),
        "gate": binary_fit(x, train, patients),
        "subtype": binary_fit(x[patients], cases, cases.diagnosis.eq("AD")),
    }


def predict(x, models):
    prob = {name: bp.probabilities(x, state).mean(axis=0) for name, state in models.items()}
    require(all(np.isfinite(v).all() and np.isclose(v.sum(), 1) for v in prob.values()), "Invalid scores")
    d, ad = prob["gate"][1], prob["subtype"][1]
    subtype = "AD" if ad >= 0.5 else "FTD"
    return dict(
        **dict(zip(FLAT, prob["flat"])),
        p_dementia=d,
        p_AD_given_dementia=ad,
        flat=CLASSES[prob["flat"].argmax()],
        subtype=subtype,
        hierarchy=subtype if d >= 0.5 else "HC",
    )


def splits(p, rows, scheme):
    population = set(p.subject)
    seen = set()
    groups = p.groupby("test_fold") if scheme == "five_fold" else p.groupby("subject")
    for fold, (_, group) in enumerate(groups, 1):
        held = set(group.subject)
        train, test = (
            bp.partition(p, rows, fold)
            if scheme == "five_fold"
            else (rows.loc[~rows.subject.isin(held)], rows.loc[rows.subject.isin(held)])
        )
        require(
            set(train.subject) == population - held
            and set(test.subject) == held
            and held.isdisjoint(seen)
            and train.index.intersection(test.index).empty
            and len(train) + len(test) == len(rows),
            "Participant split violation",
        )
        seen.update(held)
        yield fold, train, test
    require(seen == population, "Incomplete evaluation")


def evaluate(p, rows, x, scheme, out):
    folder = out / scheme
    folder.mkdir()
    audit, predictions = [], []
    for fold, train, test in splits(p, rows, scheme):
        models = fit_models(x[train.index], train[["subject", "diagnosis"]])
        params = {
            name + "_" + key: v
            for name, state in models.items()
            for key, v in zip(("mean", "scale", "coef"), state)
        }
        np.savez_compressed(folder / f"fold_{fold:02d}.npz", **params)
        cases = train[train.diagnosis.ne("HC")]
        audit.append(
            dict(
                fold=fold,
                train="|".join(sorted(train.subject.unique())),
                subtype_train="|".join(sorted(cases.subject.unique())),
                held="|".join(sorted(test.subject.unique())),
                train_windows=len(train),
                subtype_windows=len(cases),
                test_windows=len(test),
            )
        )
        for sid, group in test.groupby("subject"):
            predictions.append(
                dict(subject=sid, fold=fold, windows=len(group), **predict(x[group.index], models))
            )
        if scheme == "five_fold" or fold % 10 == 0 or fold == 73:
            print(f"{scheme} fold {fold} complete", flush=True)
    pd.DataFrame(audit).to_csv(folder / "split_audit.csv", index=False)
    result = p.merge(pd.DataFrame(predictions), on="subject", how="left", validate="one_to_one")
    require(result.windows.eq(result.subject.map(rows.subject.value_counts())).all(), "Missing windows")
    return result


def add_ensemble(data):
    d, a = data.p_dementia, data.p_AD_given_dementia
    joint = np.column_stack((d * a, d * (1 - a), 1 - d))
    blend = (joint + data[FLAT].to_numpy()) / 2
    data[["blend_" + c for c in CLASSES]] = blend
    data["blend"] = np.asarray(CLASSES)[blend.argmax(axis=1)]


def score(data, arm):
    correct = data[arm].eq(data.diagnosis)
    recalls = correct.groupby(data.diagnosis).mean()
    return dict(
        arm=arm,
        participants=len(data),
        correct=int(correct.sum()),
        balanced_accuracy=recalls.mean(),
        **{"recall_" + c: recalls[c] for c in CLASSES},
    )


def improves(a, b):
    return bool(
        a["balanced_accuracy"] > b["balanced_accuracy"] + 1e-12 and a["recall_FTD"] >= b["recall_FTD"]
    )


def report(data, folder, ensemble):
    if ensemble:
        add_ensemble(data)
    arms = ["flat", "hierarchy"] + (["blend"] if ensemble else [])
    scores = pd.DataFrame([score(data, arm) for arm in arms])
    contrasts = []
    y = data.diagnosis
    for arm in arms:
        pd.crosstab(y, data[arm]).reindex(index=CLASSES, columns=CLASSES, fill_value=0).to_csv(
            folder / f"confusion_{arm}.csv"
        )
        for other in arms[: arms.index(arm)]:
            left, right = data[arm].eq(y), data[other].eq(y)
            contrasts.append(dict(left=arm, right=other, **delta(left, right, y)))
            data[arm + "_vs_" + other] = np.select(
                [left & ~right, right & ~left, left], ["corrected", "lost", "both_correct"], "both_wrong"
            )
    cases = y.ne("HC")
    stages = pd.DataFrame(
        [
            dict(
                stage="dementia_gate",
                truth="AD or FTD",
                n=cases.sum(),
                correct=data.loc[cases, "hierarchy"].ne("HC").sum(),
            ),
            dict(
                stage="dementia_gate",
                truth="HC",
                n=(~cases).sum(),
                correct=data.loc[~cases, "hierarchy"].eq("HC").sum(),
            ),
            *[
                dict(
                    stage="subtype_only_diagnostic",
                    truth=c,
                    n=y.eq(c).sum(),
                    correct=data.loc[y.eq(c), "subtype"].eq(c).sum(),
                )
                for c in ("AD", "FTD")
            ],
        ]
    )
    stages.to_csv(folder / "stages.csv", index=False)
    data.to_csv(folder / "participant_predictions.csv", index=False)
    scores.to_csv(folder / "metrics.csv", index=False)
    comparisons = pd.DataFrame(contrasts)
    comparisons.to_csv(folder / "comparisons.csv", index=False)
    print(scores.to_string(index=False))
    print(comparisons.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--verify-data", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    require(all(digest(path) == pin for path, pin in bp.PINS.items()), "Changed study input")
    p, w, overlaps, hashes = bp.rest.manifests()
    require(
        CLASSES == ["AD", "FTD", "HC"]
        and len(hashes) == len(set(hashes.values())) == 73
        and all(s.startswith(bp.REST + "/") for s in hashes),
        "Resting cohort",
    )
    windows = w[w.seconds == 2].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        windows, pd.read_csv(bp.SUPPORT).query("seconds==2").reset_index(drop=True)
    )
    rows = windows.join(p.set_index("subject"), on="subject", validate="many_to_one")
    for scheme, count in [("five_fold", 5), ("loso", 73)]:
        require(sum(1 for _ in splits(p, rows, scheme)) == count, "Unexpected fold count")
    print(
        f"Verified {len(rows)} windows, 73 participants, five fixed folds and 73 LOSO splits.", flush=True
    )
    if args.verify_data:
        return
    out = OUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_full")
    out.mkdir(parents=True)
    print(out, flush=True)
    sources = {
        Path(v.__file__).resolve()
        for v in list(sys.modules.values())
        if getattr(v, "__file__", None) and Path(v.__file__).resolve().parent == bp.ROOT / "scripts"
    }
    meta = dict(
        status="running",
        parent_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=bp.ROOT, text=True).strip(),
        primary="Five-fold pooled participant balanced accuracy, hard hierarchy minus flat",
        preprocessing="ds004504 only, same 2 s Phase 3 windows, 7 s guards, 0.5-45 Hz, CAR, log Hann bandpower",
        fit="Unit weight per participant per fit, L2=1 softmax, unpenalized intercept, training-only scaling",
        decision="Mean probability per stage. Gate >=0.5 for dementia. Subtype >=0.5 for AD, trained on AD/FTD only.",
        binary_columns=dict(gate=["HC", "dementia"], subtype=["FTD", "AD"]),
        phase6="Only if higher five-fold BA and no lower FTD recall. Fixed equal mean of flat and joint hierarchical probabilities.",
        validation="LOSO sensitivity analysis on the same cohort, fixed rules. No tuning on LOSO.",
        bootstrap=dict(seed=42, replicates=20000, strata="diagnosis"),
        classes=CLASSES,
        channels=bp.rest.CHANNELS,
        bands=bp.BANDS,
        fs=bp.FS,
        raw_sha256=hashes,
        inputs_lf_sha256={q.relative_to(bp.ROOT).as_posix(): h for q, h in bp.PINS.items()},
        scripts_lf_sha256={q.relative_to(bp.ROOT).as_posix(): digest(q) for q in sorted(sources)},
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
    )

    def save():
        (out / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")

    save()
    rows.to_csv(out / "resting_windows.csv", index=False)
    x = bp.features(rows, overlaps)
    five = evaluate(p, rows, x, "five_fold", out)
    ensemble = improves(score(five, "hierarchy"), score(five, "flat"))
    report(five, out / "five_fold", ensemble)
    frozen = "hierarchy" if ensemble else "flat"
    if ensemble and improves(score(five, "blend"), score(five, "hierarchy")):
        frozen = "blend"
    meta.update(phase6_enabled=ensemble, frozen_arm=frozen)
    save()
    print(f"Phase 6 enabled = {ensemble}. Frozen method = {frozen}.", flush=True)
    loo = evaluate(p, rows, x, "loso", out)
    report(loo, out / "loso", ensemble)
    meta.update(status="complete", seconds=time.perf_counter() - start)
    save()
    print("Completed", out)


if __name__ == "__main__":
    main()
