"""Join completed Phase 6B outputs and check their pairing and identity."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from phase6b_statistics import A, B, C, D, ARMS, OUT, check

def main():
    stats = OUT/"phase6b_statistics/20261218T144253478053Z"
    bench = OUT/"phase6b_efficiency/20261218T144217043061Z"
    for folder in (stats,bench):
        check(json.loads((folder/"run.json").read_text())["alignment"]==C.name,"Different alignment runs")
    cp = pd.read_csv(bench/"checkpoints.csv")
    folds = pd.read_csv(C/"fold_alignment.csv")
    check(len(cp.merge(folds,on=["arm","seed","fold","sha256"],validate="one_to_one"))==275,"Checkpoint mismatch")
    check(cp[["cpu_changed_labels","cuda_changed_labels"]].eq(0).all().all(),"Changed predictions")
    timing = pd.read_csv(bench/"latency_samples.csv")
    check(len(timing)==5500 and timing.groupby("arm").size().eq(500).all() and
          timing[["cpu_ms","cuda_ms"]].gt(0).all().all(),"Latency samples")
    out = pd.read_csv(bench/"efficiency.csv",index_col="arm").loc[ARMS]
    for dev in ["cpu","cuda"]:
        for label,quantile in [("median",.5),("p95",.95)]:
            np.testing.assert_allclose(out[dev+"_"+label+"_ms"],timing.groupby("arm")[dev+"_ms"].quantile(quantile).loc[ARMS])
    scores = pd.read_csv(stats/"scores.csv")
    gaps = pd.read_csv(C/"summary.csv",index_col="arm")
    out = scores.pivot(index="arm",columns="endpoint",values="mean").loc[ARMS].join(
        gaps[["mmd2_mean","coral_mean","photic_silhouette_mean"]]).join(out)
    for name in ["domain_ba","rest_probe_ba","photic_probe_ba"]:
        np.testing.assert_allclose(out[name],gaps.loc[ARMS,name+"_mean"])
    m = pd.concat([pd.read_csv(r/"metrics.csv") for r in [A,B,D]])
    photo = m[m.condition=="photic_equal_rate"].groupby("arm")
    out["photic_ba_seed_sd"] = photo.balanced_accuracy.std()
    out["photic_macro_f1"] = photo.macro_f1.mean()
    check(len(out)==11 and not out.isna().any().any(),"Missing result")
    tests = pd.read_csv(stats/"contrasts.csv")
    check(len(tests)==330 and (tests.p_raw<=tests.p_holm_all_330).all(),"Missing tests")
    out.to_csv(bench/"combined_results.csv")
    print(out[["photic_equal_rate","domain_ba","photic_probe_ba","cpu_median_ms","cuda_median_ms","cuda_one_epoch_s"]].round(4).to_string())
    print(cp[["cpu_max_error","cuda_max_error"]].max())
    print(out[["inference_params","inference_file_bytes","macs","cuda_inference_peak_bytes"]].drop_duplicates())
    print(pd.read_csv(bench/"archived_distillation_seconds.csv"))

if __name__=="__main__":
    main()
