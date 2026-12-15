"""Compare frozen Original, Strict and FIR E participant probabilities on the same five folds."""

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_emg_complementarity as base
from analyze_emg_complementarity import C, CONDITIONS, FOLDS, NEW, OLD, PRIMARY, ROOT, digest, require

FIR = ROOT / "results/filter_consistency/20261214T083216419099Z_full"
CDAN = ROOT / "results/recovery_connectivity_cdan_1600ms/20261214T055807040164Z_full"
PACKED = ROOT / "results/photic_coverage/packed_candidates.csv"
OUT = ROOT / "supporting_materials/outputs/fir_complementarity"
PAIR = "original_strict"
TRIPLE = "original_strict_E"
CONTRASTS = [
    (TRIPLE, PAIR),
    ("original_E", "original"),
    ("original_E", "E"),
    ("strict_E", "strict"),
    ("strict_E", "E"),
    ("strict_E", PAIR),
    ("original_E", PAIR),
    (TRIPLE, "E"),
    (TRIPLE, "original"),
    ("E", "original"),
]


def check_fir(f, files):
    meta = json.loads((FIR / "run.json").read_text())
    require(
        meta["classes"] == C
        and meta["mode"] == "full"
        and meta["status"] == "complete"
        and meta["arms_config"]["E"] == dict(initialization="scratch", pretraining=None, downstream="fir"),
        "Unexpected FIR configuration",
    )
    require(
        meta["raw_sha256"] == json.loads((NEW / "run.json").read_text())["raw_sha256"], "Raw EEG mismatch"
    )
    for path, h in meta["inputs_lf_sha256"].items():
        require(digest(ROOT / path) == h, path)
    splits = pd.read_csv(FIR / "split_audit.csv").query("arm=='E'")
    require(len(splits) == 95, "Unexpected split count")
    packed = pd.read_csv(PACKED)
    packed = packed[packed.subject.isin(f.index)]
    require(len(packed) == 255, "Packed exposure changed")
    frames = []
    for k in sorted(FOLDS):
        test = set(f.index[f.test_fold == k])
        for j in (FOLDS - {k}) | {0}:
            train = set(f.index[~f.test_fold.isin([k, j])])
            expected = dict(rest_fit=train, adapt=train, test=test)
            if j:
                expected["validation"] = set(f.index[f.test_fold == j])
            sub = splits[(splits.outer == k) & (splits.inner == j)]
            require(
                sub.role.is_unique
                and {r.role: set(r.subjects.split("|")) for r in sub.itertuples()} == expected,
                "FIR fold isolation",
            )
        folder = FIR / "E" / f"fold_{k}"
        record = json.loads((folder / "complete.json").read_text())
        require(
            record["outer"] == k and record["arm"] == "E" and record["signature"] == meta["signature"],
            "Fold mismatch",
        )
        files.append(folder / "complete.json")
        for name in ("predictions.csv", "windows.csv", "validation.csv"):
            require(digest(folder / name) == record["sha256"][name], name)
            files.append(folder / name)
        history = pd.read_csv(folder / "validation.csv")
        require(
            history.outer.eq(k).all()
            and history.groupby("inner").epoch.agg(list).to_dict()
            == {j: list(range(1, 26)) for j in FOLDS - {k}},
            "FIR validation history",
        )
        p = pd.read_csv(folder / "predictions.csv")
        w = pd.read_csv(folder / "windows.csv")
        for g in (p, w):
            require(
                set(g.subject) == test
                and g.test_fold.eq(k).all()
                and g.subject.map(f.diagnosis).eq(g.diagnosis).all(),
                "FIR subject mismatch",
            )
            require(
                g[C].ge(0).all().all() and np.allclose(g[C].sum(axis=1), 1, atol=2e-6, rtol=0),
                "Invalid probabilities",
            )
        require(
            len(p) == 4 * len(test)
            and set(p.condition) == set(CONDITIONS)
            and not p.duplicated(["subject", "condition"]).any()
            and p[C].idxmax(axis=1).eq(p.prediction).all(),
            "FIR decisions",
        )
        keys = ["subject", "start_sample", "end_sample", "nominal_hz"]
        target = packed[packed.subject.isin(test)]
        pd.testing.assert_frame_equal(
            w[keys].sort_values(keys).reset_index(drop=True),
            target[keys].sort_values(keys).reset_index(drop=True),
            check_dtype=False,
        )
        for cond, avg in [
            (PRIMARY, w.groupby(["subject", "nominal_hz"])[C].mean().groupby(level=0).mean()),
            ("photic", w.groupby("subject")[C].mean()),
        ]:
            observed = p[p.condition == cond].set_index("subject").sort_index()
            require(
                avg.index.equals(observed.index) and np.allclose(avg, observed[C], atol=2e-6, rtol=0),
                "FIR pooling",
            )
        frames.append(p)
    p = pd.concat(frames, ignore_index=True)
    archived = pd.read_csv(FIR / "participant_predictions.csv").query("arm=='E'").drop(columns="arm")
    pd.testing.assert_frame_equal(p, archived.reset_index(drop=True))
    return {c: p[p.condition == c].set_index("subject").sort_index()[C] for c in CONDITIONS}


def main():
    f = base.verify()
    y = f.diagnosis
    files = [
        Path(__file__).resolve(),
        Path(base.__file__).resolve(),
        ROOT / "baseline_inputs/participant_folds.csv",
        NEW / "run.json",
        NEW / "split_audit.csv",
        OLD / "run.json",
        NEW / "strict/photic_windows.csv",
        FIR / "split_audit.csv",
        FIR / "run.json",
        FIR / "participant_predictions.csv",
        PACKED,
    ]
    inputs = {
        "original": base.load(OLD, f),
        "strict": base.load(NEW / "strict", f),
        "E": check_fir(f, files),
    }
    base.check_rates("strict", f, inputs["strict"])
    prior = [inputs["original"], inputs["strict"]]
    for path in (OLD, NEW / "strict", NEW / "standard", CDAN / "strict", CDAN / "standard"):
        files.extend([path / "participant_predictions.csv", path / "validation_history.csv"])
        if path not in (OLD, NEW / "strict"):
            prior.append(base.load(path, f, 35 if path.parent == CDAN else 25))
    persistent = pd.concat([g[PRIMARY].idxmax(axis=1).ne(y) for g in prior], axis=1).all(axis=1)
    require(persistent.sum() == 14, "Persistent subgroup changed")
    scores, paired, overlap, decisions, folds = [], [], [], [], []
    for cond in CONDITIONS:
        probs = {key: value[cond] for key, value in inputs.items()}
        for size in (2, 3):
            for names in combinations(inputs, size):
                probs["_".join(names)] = sum(probs[name] for name in names) / size
        pred = pd.DataFrame({name: p.idxmax(axis=1) for name, p in probs.items()})
        hit = pred.eq(y, axis=0)
        decisions.append(f.join(pred).assign(condition=cond, persistent_photic=persistent).reset_index())
        for name, p in probs.items():
            require(p.index.equals(f.index) and list(p) == C, "Alignment error")
            scores.append(
                dict(
                    condition=cond,
                    method=name,
                    **base.score(p, y),
                    persistent_correct=int(hit.loc[persistent, name].sum()) if cond == PRIMARY else None,
                )
            )
            for k in sorted(FOLDS):
                idx = f.test_fold.eq(k)
                folds.append(
                    dict(
                        condition=cond, method=name, fold=k, n=int(idx.sum()), **base.score(p[idx], y[idx])
                    )
                )
        for left, right in CONTRASTS:
            paired.append(
                dict(condition=cond, left=left, right=right, **base.delta(hit[left], hit[right], y))
            )
        for a, b in [*combinations(inputs, 2), (PAIR, "E")]:
            overlap.append(
                dict(
                    condition=cond,
                    left=a,
                    right=b,
                    both=int((hit[a] & hit[b]).sum()),
                    left_only=int((hit[a] & ~hit[b]).sum()),
                    right_only=int((~hit[a] & hit[b]).sum()),
                    both_wrong=int((~hit[a] & ~hit[b]).sum()),
                    same_wrong=int((~hit[a] & pred[a].eq(pred[b])).sum()),
                )
            )
    OUT.mkdir(exist_ok=True, parents=True)
    for name, rows in [("metrics", scores), ("contrasts", paired), ("overlap", overlap), ("folds", folds)]:
        table = pd.DataFrame(rows)
        table.to_csv(OUT / (name + ".csv"), index=False)
        if name != "folds":
            print(table[table.condition == PRIMARY].round(5).to_string(index=False))
    pd.concat(decisions).to_csv(OUT / "decisions.csv", index=False)
    (OUT / "inputs.json").write_text(
        json.dumps({p.relative_to(ROOT).as_posix(): digest(p) for p in files}, indent=2)
    )


if __name__ == "__main__":
    main()
