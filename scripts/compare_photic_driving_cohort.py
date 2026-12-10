"""Compare archived transfer and supervised photic predictions on the same complete-rate cohort."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_frozen_photic import KEY, ROOT, build_cache, close_memmap, evaluate, manifests, recalls, verify_raw


def main():
    results = ROOT / "results"
    driving = results / "photic_driving/20261210T060803825575Z"
    model = results / "spectral_paired_distill_matchedval_packed/20261209T112943347875Z_full"
    baseline = pd.read_csv(driving / "participant_predictions.csv").query("arm=='bandpower'")
    packed = manifests().query("layout=='packed'").copy()
    both = packed[packed.nominal_hz.isin([10, 15])]
    counts = both.groupby("subject").nominal_hz.nunique()
    assert set(baseline.subject) == set(counts[counts.eq(2)].index) and len(baseline) == 60
    restricted = both[both.subject.isin(baseline.subject)]
    keys = KEY + ["start_sample", "end_sample", "nominal_hz"]
    saved = pd.read_csv(driving / "window_snr.csv")
    pd.testing.assert_frame_equal(restricted[keys].sort_values(keys).reset_index(drop=True),
                                  saved.loc[saved.subject.isin(baseline.subject), keys].sort_values(keys).reset_index(drop=True))
    # The evaluator checks the first layout against all 73 archived predictions.
    rows = pd.concat([packed.assign(layout="canonical"), restricted.assign(layout="10_15"),
                      restricted.assign(layout=restricted.nominal_hz.astype(str))], ignore_index=True)
    verify_raw(rows)
    with tempfile.TemporaryDirectory() as tmp:
        cache, channels = build_cache(rows, Path(tmp) / "windows.bin")
        try:
            pred = evaluate("paired_distill", model, rows, cache, channels, "cpu")
        finally:
            close_memmap(cache)
    pred = pred[pred.subject.isin(baseline.subject)].copy()
    rate_rows = pred[pred.layout.isin(["10", "15"])]
    equal = rate_rows.groupby(KEY)[["AD","FTD","HC"]].mean()
    equal["prediction"] = equal.idxmax(axis=1)
    equal["windows"] = rate_rows.groupby(KEY).windows.sum()
    equal["arm"] = "equal_rate"
    pred = pred[pred.layout.isin(["canonical","10_15"])].copy()
    pred["arm"] = pred.layout.map({"canonical":"packed_all", "10_15":"packed_10_15"})
    baseline = baseline.assign(windows=baseline.subject.map(restricted.subject.value_counts()))
    frame = pd.concat([pred[baseline.columns], equal.reset_index()[baseline.columns], baseline], ignore_index=True)
    truth = frame.assign(correct=frame.diagnosis.eq(frame.prediction).astype(int)).pivot(index=KEY, columns="arm", values="correct")
    assert truth.shape == (60, 4) and truth.notna().all().all()
    metrics, comparisons = [], []
    for arm, group in frame.groupby("arm"):
        r = recalls(group)
        metrics.append(dict(arm=arm, windows=group.windows.sum(), balanced_accuracy=r.mean(), **r.to_dict()))
    for left, right in [("equal_rate","packed_10_15"), ("packed_all","bandpower"), ("packed_10_15","bandpower"), ("packed_10_15","packed_all")]:
        delta = truth[left] - truth[right]
        rng = np.random.default_rng(42)
        draws = [rng.choice(v.to_numpy(), (20000,len(v))).mean(axis=1) for _,v in delta.groupby(level="diagnosis")]
        low, high = np.quantile(np.mean(draws,axis=0), [.025,.975])
        comparisons.append(dict(left=left,right=right,gain=delta.groupby(level="diagnosis").mean().mean(),
                                corrected=delta.eq(1).sum(),newly_incorrect=delta.eq(-1).sum(),low=low,high=high))
    out = results / "photic_driving_same_cohort"
    out.mkdir(exist_ok=True)
    frame.to_csv(out/"participant_predictions.csv", index=False)
    for name, values in [("metrics",metrics),("paired_comparisons",comparisons)]:
        table = pd.DataFrame(values)
        table.to_csv(out/(name+".csv"), index=False)
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
