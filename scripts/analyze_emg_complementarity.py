"""Frozen participant-level EMG comparison. No training, tuning or label-dependent fusion."""

from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results/spectral_paired_distill_matchedval_packed_emg_robust/20261210T110201376464Z_full"
NEW = ROOT / "results/recovery_emg_1600ms/20261214T052450206390Z_full"
OUT = ROOT / "supporting_materials/outputs/emg_complementarity"
C = ["AD", "FTD", "HC"]
PRIMARY = "photic_equal_rate"
CONDITIONS = [PRIMARY, "photic", "eyes_closed", "eyes_closed_matched"]
FOLDS = set(range(1, 6))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    old, new = [json.loads((p / "run.json").read_text()) for p in (OLD, NEW)]
    require(old["classes"] == new["classes"] == C and old["mode"] == new["mode"] == "full", "Run mismatch")
    require(new["reference"] == OLD.relative_to(ROOT).as_posix(), "Wrong historical reference")
    require(
        len(old["raw_sha256"]) == 219 and old["raw_sha256"].items() <= new["raw_sha256"].items(),
        "EEG mismatch",
    )
    for filename, h in new["inputs_lf_sha256"].items():
        require(digest(ROOT / filename) == h, filename)
    key = "baseline_inputs/participant_folds.csv"
    require(old["file_sha256"][key] == digest(ROOT / key), "Original folds changed")
    f = pd.read_csv(ROOT / key).set_index("subject").sort_index()
    require(
        f.index.is_unique and len(f) == 73 and set(f.test_fold) == FOLDS and set(f.diagnosis) == set(C),
        "Cohort",
    )
    splits = pd.read_csv(NEW / "split_audit.csv")
    for arm in ("standard", "strict"):
        sub = splits[splits.arm == arm]
        require(len(sub) == 95, "Invalid split count")
        for k in FOLDS:
            for j in (FOLDS - {k}) | {0}:
                part = sub[(sub.outer == k) & (sub.inner == j)]
                train = set(f.index[~f.test_fold.isin([k, j])])
                expected = dict(rest_fit=train, photic_adapt=train, test=set(f.index[f.test_fold == k]))
                if j:
                    expected["rest_validate"] = set(f.index[f.test_fold == j])
                require(
                    part.role.is_unique
                    and {r.role: set(r.subjects.split("|")) for r in part.itertuples()} == expected,
                    "Split violation",
                )
    return f


def load(path, f, epochs=25):
    history = pd.read_csv(path / "validation_history.csv")
    counts = history.groupby(["outer", "inner"]).epoch.agg(list).to_dict()
    require(
        counts == {(i, j): list(range(1, epochs + 1)) for i in FOLDS for j in FOLDS - {i}},
        "Inner fold history",
    )
    data = pd.read_csv(path / "participant_predictions.csv")
    require(len(data) == 292, "Unexpected prediction count")
    frames = {}
    for cond in CONDITIONS:
        a = data[data.condition == cond].set_index("subject").sort_index()
        require(
            a.index.equals(f.index) and a.test_fold.equals(f.test_fold) and a.diagnosis.equals(f.diagnosis),
            "Pairing violation",
        )
        p = a[C]
        require(p.ge(0).all().all() and np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0), "Probabilities")
        require(p.idxmax(axis=1).eq(a.prediction).all(), "Prediction mismatch")
        frames[cond] = p
    return frames


def check_rates(arm, f, frames, run=NEW):
    w = pd.read_csv(run / arm / "photic_windows.csv")
    manifest = pd.read_csv(
        ROOT / "baseline_inputs" / ("paired_1.6s_strict.csv" if arm == "strict" else "paired_1.6s.csv")
    )
    cols = [
        "subject",
        "test_fold",
        "start_sample",
        "end_sample",
        "support_start",
        "support_end",
        "nominal_hz",
    ]

    def ordered(frame):
        return frame[cols].sort_values(cols).reset_index(drop=True)

    require(ordered(w).equals(ordered(manifest[manifest.dataset == "ds006036"])), "Photic window mismatch")
    require(w.diagnosis.eq(w.subject.map(f.diagnosis)).all(), "Label mismatch")
    by_rate = w.groupby(["subject", "nominal_hz"])[C].mean()
    for cond, p in [(PRIMARY, by_rate.groupby(level=0).mean()), ("photic", w.groupby("subject")[C].mean())]:
        require(np.allclose(p, frames[cond], atol=1e-6, rtol=0), "Pooling mismatch")
    minus5 = by_rate.drop(index=5, level=1).groupby(level=0).mean()
    require(minus5.index.equals(f.index), "Missing subject after dropping 5 Hz")
    return minus5


def fuse(p, q):
    require(p.index.equals(q.index) and list(p) == list(q) == C, "Unaligned probability matrices")
    return (p + q) / 2


def score(p, truth):
    hit = p.idxmax(axis=1).eq(truth)
    rec = hit.groupby(truth).mean()
    return dict(correct=int(hit.sum()), balanced_accuracy=rec.mean(), **rec.to_dict())


def delta(a, b, truth):
    change = a.astype(int) - b.astype(int)
    rng = np.random.default_rng(42)
    boot = np.mean(
        [rng.choice(v.to_numpy(), (20000, len(v))).mean(1) for _, v in change.groupby(truth)], axis=0
    )
    low, high = np.quantile(boot, [0.025, 0.975])
    return dict(
        gain=change.groupby(truth).mean().mean(),
        low=low,
        high=high,
        corrected=int((change == 1).sum()),
        lost=int((change == -1).sum()),
    )


def main():
    f = verify()
    old = load(OLD, f)
    std = load(NEW / "standard", f)
    strict = load(NEW / "strict", f)
    results, changes, paired = [], [], []
    for cond in CONDITIONS:
        probs = {
            "original": old[cond],
            "standard": std[cond],
            "mean": fuse(old[cond], std[cond]),
            "strict": strict[cond],
            "original_strict": fuse(old[cond], strict[cond]),
        }
        for name, p in probs.items():
            results.append(dict(condition=cond, method=name, **score(p, f.diagnosis)))
        a = f.copy()
        for name in probs:
            a[name] = probs[name].idxmax(axis=1)
        hit = a[list(probs)].eq(f.diagnosis, axis=0)
        a["outcome"] = np.select(
            [hit.original & hit.standard, hit.original, hit.standard],
            ["both", "original_only", "standard_only"],
            default="neither",
        )
        a["agree"] = a.original == a.standard
        a["mean_correct"] = hit["mean"]
        a["condition"] = cond
        changes.append(
            a.join(probs["mean"].add_prefix("mean_"))
            .join(probs["original_strict"].add_prefix("original_strict_"))
            .reset_index()
        )
        for left, right in [
            ("mean", "original"),
            ("mean", "standard"),
            ("standard", "original"),
            ("original_strict", "original"),
            ("original_strict", "strict"),
            ("original_strict", "mean"),
        ]:
            paired.append(
                dict(
                    condition=cond,
                    comparison=left + "-" + right,
                    **delta(hit[left], hit[right], f.diagnosis)
                )
            )
    for arm, frames in [("standard", std), ("strict", strict)]:
        results.append(
            dict(
                condition="exploratory_without_5hz",
                method=arm,
                **score(check_rates(arm, f, frames), f.diagnosis)
            )
        )
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("metrics", pd.DataFrame(results)),
        ("changes", pd.concat(changes)),
        ("paired", pd.DataFrame(paired)),
    ]:
        frame.to_csv(OUT / (name + ".csv"), index=False)
        if name != "changes":
            print(frame.round(5).to_string(index=False))
    primary = changes[0]
    for col in ("diagnosis", "test_fold", "agree", "mean_correct"):
        print(pd.crosstab(primary[col], primary.outcome))
    print(primary.groupby(["test_fold", "diagnosis"]).size().unstack())
    print(pd.crosstab(primary.diagnosis, primary["mean"]))
    print(primary[~primary.agree].iloc[:, :9].to_string(index=False))
    files = [
        path / name
        for path in (OLD, NEW / "standard", NEW / "strict")
        for name in ("participant_predictions.csv", "validation_history.csv")
    ]
    files += [
        NEW / "split_audit.csv",
        NEW / "run.json",
        OLD / "run.json",
        NEW / "standard/photic_windows.csv",
        NEW / "strict/photic_windows.csv",
        Path(__file__).resolve(),
    ]
    (OUT / "inputs.json").write_text(
        json.dumps({p.relative_to(ROOT).as_posix(): digest(p) for p in files}, indent=2)
    )


if __name__ == "__main__":
    main()
