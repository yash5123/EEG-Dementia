"""Nested resting fusion on five fixed participant folds. Only the 2 s resting signals enter models."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import train_resting_bandpower as bp
import train_resting_connectivity as rc
import numpy as np
import pandas as pd
import scipy
from scipy.special import softmax
import torch

from analyze_emg_complementarity import delta, digest, require
from compare_resting_reference_distillation import fit_balanced_multinomial_logit
from eeg_signal import FS, prepare_signal, read_signal
from train_bandpower_baseline import OUTPUTS, ROOT, REST, TABLES, checksum
from train_masked_emg import write_json

rest, cnn = bp.rest, rc.cnn
C, KEY, FOLDS = bp.C, bp.KEY, rest.FOLDS
BASES = ("connectivity", "bandpower", "mdm")
FUSIONS = {
    "connectivity_bandpower": BASES[:2],
    "connectivity_mdm": ("connectivity", "mdm"),
    "all_three": BASES,
}
REG = 0.2
OUT = OUTPUTS / "resting_fusion"


def roles(people, outer, inner=0, tune=0):
    roles = [k for k in (outer, inner, tune) if k]
    require(outer in FOLDS and set(roles) <= set(FOLDS) and len(set(roles)) == len(roles), "Invalid roles")
    train = people[~people.test_fold.isin(roles)]
    score = people[people.test_fold == (tune or inner or outer)]
    require(
        len(train)
        and len(score)
        and people.subject.is_unique
        and set(train.diagnosis) == set(C)
        and not set(train.subject) & set(score.subject),
        "Participant collision or missing class",
    )
    return train, score


def subset(rows, people):
    g = rows[rows.subject.isin(people.subject)]
    pd.testing.assert_frame_equal(
        g[KEY].drop_duplicates().reset_index(drop=True),
        people[KEY].reset_index(drop=True),
        check_dtype=False,
    )
    return g


def audit_plan(p, rows):
    require(
        p.index.equals(pd.RangeIndex(73))
        and rows.index.equals(pd.RangeIndex(24613))
        and rows.dataset.eq(REST).all()
        and rows.seconds.eq(2).all()
        and rows.groupby("subject").size().min() >= rc.DRAWS,
        "Unexpected layout",
    )
    subset(rows, p)
    records = []
    for k in FOLDS:
        for j in (0, *FOLDS):
            if j == k:
                continue
            for t in (0, *FOLDS):
                if t and t in (k, j):
                    continue
                train, score = roles(p, k, j, t)
                a, b = subset(rows, train), subset(rows, score)
                blocked = rows[rows.test_fold.isin([k, j, t])]
                require(
                    a.index.intersection(blocked.index).empty
                    and not b.test_fold.isin([k, j] if t else ([k] if j else [])).any(),
                    "Forbidden EEG",
                )
                records.append(
                    dict(
                        outer=k,
                        inner=j,
                        tune=t,
                        stage="epoch_selection" if t else "prediction",
                        train="|".join(train.subject),
                        evaluate="|".join(score.subject),
                        outer_test="|".join(p.subject[p.test_fold == k]),
                        train_windows=len(a),
                        evaluation_windows=len(b),
                    )
                )
    require(len(records) == 105, "Incomplete split audit")
    return pd.DataFrame(records)


def extract(p, rows, overlaps, cache):
    # Reuse the exact Phase 3 extractor. The other two representations share a second per-record pass.
    powers = bp.features(rows, overlaps)
    recs = (
        pd.read_csv(TABLES / "recordings.csv")
        .query("dataset==@REST and source=='raw'")
        .set_index("subject")
    )
    flags = pd.read_csv(TABLES / "suspect_intervals.csv").query("dataset==@REST and source=='raw'")
    covs = []
    for i, (sid, g) in enumerate(rows.groupby("subject")):
        require(p.subject.iloc[i] == sid, "Covariance order")
        _, x, names = read_signal(recs.loc[sid])
        require(names == rest.CHANNELS, "Montage changed")
        shared, _, bad, y = prepare_signal(x, overlaps.loc[sid], flags[flags.subject == sid], False)
        for r in g.itertuples():
            a, b = r.start_sample, r.end_sample
            z = y[:, a:b]
            require(
                z.shape == (19, 2 * FS) and np.isfinite(z).all() and not (shared[a:b] | bad[a:b]).any(),
                "Invalid connectivity window",
            )
            cache[r.Index] = (z - z.mean(axis=0)) / 20.0
        _, logs = rest.window_features(y, g.start_sample.to_numpy(), 2)
        covs.append(rest.spectral(logs.mean(axis=0), np.exp))
    cache.flush()
    cov = np.stack(covs)
    require(cov.shape == (73, 5, 18, 18) and np.isfinite(cov).all(), "Invalid covariance features")
    return powers, cov


def fit_cnn(cache, ids, train, valid, epochs, seed, device):
    labels = np.full(len(ids), -1, dtype=np.int64)
    labels[train.index] = pd.Categorical(train.diagnosis, categories=C).codes
    require(np.count_nonzero(labels >= 0) == len(train), "Missing fit labels")
    return cnn.fit_fold(
        torch,
        rc.Restricted(cache, ids, train),
        train,
        None,
        valid,
        labels,
        epochs,
        device,
        seed,
        mode="rest_only",
        balanced=True,
        alpha_sim_prob=0.0,
        src_per_person=rc.DRAWS,
        validation_cache=rc.Restricted(cache, ids, valid) if valid is not None else None,
    )


def select_epoch(p, rows, cache, ids, k, j, device, smoke):
    history = []
    for t in FOLDS:
        if t in (k, j):
            continue
        fit, valid = roles(p, k, j, t)
        seed = cnn.SEED + 10 * k + t + (10000 + 1000 * j if j else 0)
        model, h = fit_cnn(
            cache, ids, subset(rows, fit), subset(rows, valid), 1 if smoke else cnn.MAX_EPOCHS, seed, device
        )
        del model
        history.extend(dict(outer=k, inner=j, tune=t, seed=seed, **v) for v in h)
    table = pd.DataFrame(history)
    curve = table.pivot(index="tune", columns="epoch", values="balanced_accuracy").to_numpy()
    require(
        curve.shape == (3 if j else 4, 1 if smoke else cnn.MAX_EPOCHS)
        and np.isfinite(curve).all()
        and np.isfinite(table.source_loss).all(),
        "Incomplete epoch selection",
    )
    return int(cnn.smooth_scores(curve).argmax()) + 1, table


def mdm(train_cov, labels, test_cov):
    matrices, distances = {}, []
    for c in C:
        inv = rest.spectral(rest.airm_mean(train_cov[labels == c]), lambda x: x**-0.5)
        matrices["mdm_" + c] = inv
        eig = np.linalg.eigvalsh(rest.sym(inv @ test_cov @ inv))
        require((eig > 0).all(), "Invalid Riemannian distance")
        distances.append(np.square(np.log(eig)).sum(axis=(1, 2)))
    return -np.column_stack(distances), matrices


def base_predictions(p, rows, cache, ids, powers, cov, k, j, device, smoke, folder):
    fit, test = roles(p, k, j)
    train, evaluate = subset(rows, fit), subset(rows, test)
    epochs, history = select_epoch(p, rows, cache, ids, k, j, device, smoke)
    seeds = [cnn.SEED + 100 * k + i + (20000 + 1000 * j if j else 0) for i in range(1 if smoke else 3)]
    models = [fit_cnn(cache, ids, train, None, epochs, seed, device)[0] for seed in seeds]
    # Mask evaluation diagnoses even during the participant aggregation used for scoring.
    pred, _ = cnn.predict_models(
        torch, models, rc.Restricted(cache, ids, evaluate), evaluate.assign(diagnosis="masked"), device
    )
    require(pred.subject.tolist() == test.subject.tolist(), "CNN order")
    conn = pred[C].to_numpy(dtype=float)
    bp_state = bp.fit_source(powers[train.index], train)
    power = np.stack(
        [bp.probabilities(powers[g.index], bp_state).mean(0) for _, g in evaluate.groupby("subject")]
    )
    scores, state = mdm(cov[fit.index], fit.diagnosis.to_numpy(), cov[test.index])
    require(
        np.isfinite(scores).all() and np.allclose(conn.sum(1), 1) and np.allclose(power.sum(1), 1),
        "Invalid base outputs",
    )
    if not j:
        torch.save(
            {
                str(s): {n: w.cpu() for n, w in model.state_dict().items()}
                for s, model in zip(seeds, models)
            },
            folder / "connectivity.pt",
        )
        np.savez_compressed(
            folder / "classical.npz",
            bp_mean=bp_state[0],
            bp_scale=bp_state[1],
            bp_coef=bp_state[2],
            **state,
        )
    values = {
        "connectivity": np.log(np.maximum(conn, 1e-12)),
        "bandpower": np.log(np.maximum(power, 1e-12)),
        "mdm": scores,
    }
    frame = test[["subject", "test_fold"]].copy()
    frame["outer"] = k
    frame["inner"] = j
    for name, x in values.items():
        frame[columns(name)] = x - x.mean(axis=1, keepdims=True)
    selection = dict(
        outer=k, inner=j, epochs=epochs, seeds="|".join(map(str, seeds)), train="|".join(fit.subject)
    )
    return frame, history, selection


def columns(name):
    return [f"{name}_{c}" for c in C]


def design(frame, names):
    return frame[[col for name in names for col in columns(name)]].to_numpy(dtype=float)


def stack(development, oof, k):
    require(
        development.subject.is_unique
        and not development.test_fold.eq(k).any()
        and oof.index.equals(development.index)
        and oof.subject.equals(development.subject)
        and oof.outer.eq(k).all()
        and oof.inner.eq(development.test_fold).all()
        and oof.test_fold.equals(development.test_fold)
        and set(oof.inner) == set(FOLDS) - {k}
        and np.isfinite(design(oof, BASES)).all(),
        "Invalid inner predictions for stacking",
    )
    state = {}
    for name, names in FUSIONS.items():
        x = design(oof, names)
        mu, sd = x.mean(0), x.std(0)
        sd[sd < 1e-10] = 1.0
        coef = fit_balanced_multinomial_logit((x - mu) / sd, development.diagnosis.to_numpy(), C=REG)
        state.update({name + "_mean": mu, name + "_scale": sd, name + "_coef": coef})
    return state


def predict(test, frame, state, k):
    require(
        frame.index.equals(test.index)
        and frame.subject.equals(test.subject)
        and frame.outer.eq(k).all()
        and frame.inner.eq(0).all()
        and frame.test_fold.eq(k).all()
        and test.test_fold.eq(k).all(),
        "Outer prediction mismatch",
    )
    logits = {s: design(frame, [s]) for s in BASES}
    for name, names in FUSIONS.items():
        z = (design(frame, names) - state[name + "_mean"]) / state[name + "_scale"]
        coef = state[name + "_coef"]
        logits[name] = z @ coef[:-1] + coef[-1]
    results = []
    for name, x in logits.items():
        prob = softmax(x, axis=1)
        require(np.isfinite(prob).all() and np.allclose(prob.sum(1), 1), "Invalid probabilities")
        g = test[KEY].copy()
        g[C] = prob
        g["prediction"] = np.asarray(C)[prob.argmax(1)]
        results.append(g.assign(arm=name))
    return pd.concat(results, ignore_index=True)


def run_fold(p, rows, cache, ids, powers, cov, k, device, smoke, out, signature):
    folder = out / f"fold_{k}"
    folder.mkdir(exist_ok=True)
    done = folder / "complete.json"
    files = [
        "inner_predictions.csv",
        "epoch_history.csv",
        "selection.csv",
        "base_scores.csv",
        "predictions.csv",
        "connectivity.pt",
        "classical.npz",
        "fusion.npz",
    ]
    if done.exists():
        meta = json.loads(done.read_text())
        require(
            meta["signature"] == signature
            and meta["outer"] == k
            and all(checksum(folder / n) == meta["sha256"][n] for n in files),
            "Invalid completed fold",
        )
        print(f"Reusing verified fold {k}", flush=True)
        return
    start = time.perf_counter()
    dev, test = roles(p, k)
    frames, histories, choices = [], [], []
    for j in FOLDS:
        if j == k:
            continue
        f, h, selection = base_predictions(p, rows, cache, ids, powers, cov, k, j, device, smoke, folder)
        frames.append(f)
        histories.append(h)
        choices.append(selection)
        print(f"Outer {k}, inner {j} complete, {selection['epochs']} refit epochs", flush=True)
    oof = pd.concat(frames, verify_integrity=True).sort_index()
    state = stack(dev, oof, k)
    np.savez_compressed(folder / "fusion.npz", classes=np.asarray(C), **state)
    oof.to_csv(folder / "inner_predictions.csv", index=False)
    outer, h, choice = base_predictions(p, rows, cache, ids, powers, cov, k, 0, device, smoke, folder)
    outer.to_csv(folder / "base_scores.csv", index=False)
    predictions = predict(test, outer, state, k)
    predictions.to_csv(folder / "predictions.csv", index=False)
    pd.concat(histories + [h]).to_csv(folder / "epoch_history.csv", index=False)
    pd.DataFrame(choices + [choice]).to_csv(folder / "selection.csv", index=False)
    elapsed = time.perf_counter() - start
    write_json(
        done,
        dict(
            outer=k, signature=signature, seconds=elapsed, sha256={n: checksum(folder / n) for n in files}
        ),
    )
    print(f"Outer fold {k} complete in {elapsed:.1f}s", flush=True)


def report(p, out, folds, smoke):
    expected = p[p.test_fold.isin(folds)].reset_index(drop=True)
    parts = []
    for k in folds:
        g = pd.read_csv(out / f"fold_{k}" / "predictions.csv")
        require(g.test_fold.eq(k).all(), "Prediction stored under wrong fold")
        parts.append(g)
    frame = pd.concat(parts, ignore_index=True)
    metrics, hits = [], {}
    for name, g in frame.groupby("arm"):
        g = g.sort_values("subject").reset_index(drop=True)
        pd.testing.assert_frame_equal(g[KEY], expected, check_dtype=False)
        require(
            g[C].ge(0).all().all()
            and np.allclose(g[C].sum(axis=1), 1)
            and g[C].idxmax(axis=1).eq(g.prediction).all(),
            "Prediction mismatch",
        )
        hits[name] = g.prediction.eq(expected.diagnosis)
        recall = hits[name].groupby(expected.diagnosis).mean()
        metrics.append(
            dict(
                arm=name,
                participants=len(g),
                correct=int(hits[name].sum()),
                balanced_accuracy=recall.mean(),
                **{"recall_" + c: recall[c] for c in C},
            )
        )
    require(set(hits) == set(BASES) | set(FUSIONS), "Missing model")
    frame.to_csv(out / "participant_predictions.csv", index=False)
    if smoke:
        print("Smoke test passed for three base models and three fusions. No performance estimates.")
        return
    contrasts = pd.DataFrame(
        [
            dict(left=a, right=b, **delta(hits[a], hits[b], expected.diagnosis))
            for a in FUSIONS
            for b in BASES
        ]
    )
    contrasts.to_csv(out / "comparisons.csv", index=False)
    scores = pd.DataFrame(metrics)
    scores.to_csv(out / "metrics.csv", index=False)
    frame.pivot(index=KEY, columns="arm", values="prediction").to_csv(out / "participant_changes.csv")
    print(scores.to_string(index=False))
    print(contrasts.to_string(index=False))


def main():
    args = rc.parse_args(__doc__)
    require(all(digest(q) == h for q, h in bp.PINS.items()), "Changed input manifest or classifier")
    p, w, overlaps, hashes = rest.manifests()
    require(
        len(hashes) == len(set(hashes.values())) == 73 and all(q.startswith(REST + "/") for q in hashes),
        "Unexpected raw file inventory",
    )
    windows = w[w.seconds == 2].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        windows, pd.read_csv(bp.SUPPORT).query("seconds==2").reset_index(drop=True)
    )
    rows = windows.join(p.set_index("subject"), on="subject", validate="many_to_one").assign(dataset=REST)
    audit = audit_plan(p, rows)
    print(
        "Verified 73 participants, 24,613 windows, 80 epoch-selection and 25 prediction splits.", flush=True
    )
    if args.verify_data:
        return
    sources = {
        Path(v.__file__).resolve()
        for v in list(sys.modules.values())
        if getattr(v, "__file__", None) and Path(v.__file__).resolve().parent == ROOT / "scripts"
    }
    folds = list(FOLDS[:1] if args.smoke else FOLDS)
    protocol = dict(
        mode="smoke" if args.smoke else "full",
        folds=folds,
        classes=C,
        base_models=BASES,
        fusions=FUSIONS,
        primary="all_three minus bandpower, pooled outer participant balanced accuracy",
        controls="All three base models refitted independently in each training pool",
        stacking="Centered log probabilities for CNN and BP, centered negative squared AIRM distances for MDM. Standardize on inner OOF rows, balanced multinomial logistic regression.",
        stack_C=REG,
        selection="CNN epoch chosen by smoothed mean BA on remaining training folds, first maximum",
        refit_seeds=1 if args.smoke else 3,
        epochs=1 if args.smoke else cnn.MAX_EPOCHS,
        horizon=cnn.MAX_EPOCHS,
        seed=cnn.SEED,
        draws=rc.DRAWS,
        batch=cnn.BATCH,
        fs=FS,
        channels=rest.CHANNELS,
        bands=bp.BANDS,
        covariance_shrinkage=rest.SHRINK,
        bootstrap=dict(strata="diagnosis", replicates=20000, seed=42),
        raw_sha256=hashes,
        inputs_lf_sha256={q.relative_to(ROOT).as_posix(): h for q, h in bp.PINS.items()},
        scripts_lf_sha256={q.relative_to(ROOT).as_posix(): digest(q) for q in sorted(sources)},
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
    )
    signature = sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if args.resume:
        out = args.resume.resolve()
        require(out.parent == OUT.resolve() and out.name.endswith("_full"), "Wrong resume folder")
        meta = json.loads((out / "run.json").read_text())
        require(
            meta["status"] == "running" and meta["signature"] == signature,
            "Finished run or changed protocol",
        )
    else:
        out = OUT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + protocol["mode"])
        out.mkdir(parents=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        meta = dict(**protocol, signature=signature, status="running", commit=commit)
        write_json(out / "run.json", meta)
    print(out, flush=True)
    audit.to_csv(out / "split_audit.csv", index=False)
    rows.to_csv(out / "resting_windows.csv", index=False)
    ids = np.arange(len(rows))[:, None]
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        cache = np.memmap(Path(tmp) / "rest.bin", mode="w+", dtype="float32", shape=(len(rows), 19, 2 * FS))
        try:
            powers, cov = extract(p, rows, overlaps, cache)
            print("Resting features ready. Starting nested fits.", flush=True)
            for k in folds:
                run_fold(
                    p,
                    rows,
                    cache,
                    ids,
                    powers,
                    cov,
                    k,
                    torch.device(args.device),
                    args.smoke,
                    out,
                    signature,
                )
        finally:
            cnn.close_memmap(cache)
    report(p, out, folds, args.smoke)
    meta.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(out / "run.json", meta)
    print("Completed", out, flush=True)


if __name__ == "__main__":
    main()
