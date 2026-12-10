"""Evaluate fold-disjoint resting probability fusion and 3-class vs binary benchmarks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score

from evaluate_equal_rate_photic import KEY, paired_bootstrap_delta
from train_bandpower_baseline import CLASSES, ROOT, checksum
from train_source_cnn import recalls

CLASS_LIST = CLASSES.tolist()
SOURCES = (
    ("rest_conn_extra87", "results/connectivity_cdan_extra87/20261209T085226964359Z_full/participant_predictions.csv",
     "condition == 'eyes_closed'"),
    ("rest_bandpower", "results/bandpower_baseline/20261209T054537952574Z/participant_predictions.csv",
     "condition == 'eyes_closed'"),
    ("rest_spectral_extra87", "results/spectral_source_only_extra87/20261209T100411895386Z_full/participant_predictions.csv",
     "condition == 'eyes_closed'"),
    ("rest_packed_distill", "results/spectral_paired_distill_matchedval_packed/20261209T112943347875Z_full/participant_predictions.csv",
     "condition == 'eyes_closed'"),
    ("photo_spectral_cdan", "results/spectral_cdan/20261209T073153292662Z_full/participant_predictions.csv",
     "condition == 'photic'"),
    ("photo_packed_flat", "results/spectral_paired_distill_matchedval_packed/20261209T112943347875Z_full/participant_predictions.csv",
     "condition == 'photic'"),
    ("photo_equal_rate", "results/photic_equal_rate/participant_predictions.csv",
     "aggregation == 'equal_rate'"),
)


def load_arm(rel_path, expr):
    """Load one archived prediction table and index canonically by KEY."""
    df = pd.read_csv(ROOT / rel_path).query(expr).copy()
    return df.sort_values(KEY).reset_index(drop=True)


def fit_nested_blend(conn_df, bp_df):
    """Select convex connectivity/bandpower blend strictly within each outer training partition."""
    weights_grid = np.round(np.linspace(0.0, 1.0, 11), 2)
    fold_rows, pred_rows = [], []
    p_cn = conn_df[CLASS_LIST].to_numpy(dtype=float)
    p_bp = bp_df[CLASS_LIST].to_numpy(dtype=float)
    truth_all = conn_df["diagnosis"].to_numpy()
    folds = conn_df["test_fold"].to_numpy()

    for outer in sorted(conn_df["test_fold"].unique()):
        tr = folds != outer
        te = folds == outer
        best_w, best_ba = 0.5, -1.0
        for w in weights_grid:
            blend = w * p_cn[tr] + (1.0 - w) * p_bp[tr]
            pred_tr = CLASSES[blend.argmax(axis=1)]
            ba = float(recall_score(truth_all[tr], pred_tr, labels=CLASS_LIST, average="macro"))
            if ba > best_ba + 1e-12 or (abs(ba - best_ba) <= 1e-12 and abs(w - 0.5) < abs(best_w - 0.5)):
                best_w, best_ba = float(w), ba
        te_probs = best_w * p_cn[te] + (1.0 - best_w) * p_bp[te]
        fold_rows.append(dict(test_fold=int(outer), selected_w_conn=best_w, train_ba=best_ba))
        te_df = conn_df.loc[te, KEY].copy().reset_index(drop=True)
        te_df[CLASS_LIST] = te_probs
        te_df["prediction"] = CLASSES[te_probs.argmax(axis=1)]
        pred_rows.append(te_df)

    preds = pd.concat(pred_rows, ignore_index=True).sort_values(KEY).reset_index(drop=True)
    return preds, pd.DataFrame(fold_rows)


def fit_nested_logistic_stack(dfs_dict, names):
    """Fit a low-complexity multinomial logistic meta-learner on log-odds strictly per outer fold."""
    base = dfs_dict[names[0]]
    x_list = [np.log(dfs_dict[n][CLASS_LIST].to_numpy(dtype=float).clip(1e-6)) for n in names]
    X = np.hstack(x_list)
    y = base["diagnosis"].to_numpy()
    folds = base["test_fold"].to_numpy()
    pred_rows = []
    for outer in sorted(base["test_fold"].unique()):
        tr, te = folds != outer, folds == outer
        clf = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced")
        clf.fit(X[tr], y[tr])
        prob = clf.predict_proba(X[te])
        class_order = list(clf.classes_)
        col_idx = [class_order.index(c) for c in CLASS_LIST]
        prob = prob[:, col_idx]
        te_df = base.loc[te, KEY].copy().reset_index(drop=True)
        te_df[CLASS_LIST] = prob
        te_df["prediction"] = CLASSES[prob.argmax(axis=1)]
        pred_rows.append(te_df)
    return pd.concat(pred_rows, ignore_index=True).sort_values(KEY).reset_index(drop=True)


def evaluate_decomposition(df, label):
    """Compute 3-class and implied binary diagnostic metrics from 3-class probability vectors."""
    r = recalls(df)
    acc = float(df["prediction"].eq(df["diagnosis"]).mean())
    macro_f1 = float(f1_score(df["diagnosis"], df["prediction"], labels=CLASS_LIST, average="macro"))

    dem_true = df["diagnosis"].ne("HC").to_numpy()
    dem_pred = df["prediction"].ne("HC").to_numpy()
    dem_score = 1.0 - df["HC"].to_numpy(dtype=float)
    dem_sens = float(dem_pred[dem_true].mean())
    dem_spec = float((~dem_pred[~dem_true]).mean())

    def pairwise(pos, neg):
        sub = df[df["diagnosis"].isin([pos, neg])]
        y_bin = sub["diagnosis"].eq(pos).to_numpy()
        p_pos = sub[pos].to_numpy(dtype=float)
        p_neg = sub[neg].to_numpy(dtype=float)
        score = p_pos / np.maximum(p_pos + p_neg, 1e-12)
        return float(((p_pos > p_neg) == y_bin).mean()), float(roc_auc_score(y_bin, score))

    ad_hc_acc, ad_hc_auc = pairwise("AD", "HC")
    ftd_hc_acc, ftd_hc_auc = pairwise("FTD", "HC")
    ad_ftd_acc, ad_ftd_auc = pairwise("AD", "FTD")

    return dict(
        model=label,
        participants=len(df),
        three_class_ba=float(r.mean()),
        three_class_acc=acc,
        three_class_macro_f1=macro_f1,
        recall_AD=float(r["AD"]),
        recall_FTD=float(r["FTD"]),
        recall_HC=float(r["HC"]),
        dem_vs_hc_acc=float((dem_true == dem_pred).mean()),
        dem_vs_hc_ba=float(0.5 * (dem_sens + dem_spec)),
        dem_vs_hc_sens=dem_sens,
        dem_vs_hc_spec=dem_spec,
        dem_vs_hc_auc=float(roc_auc_score(dem_true, dem_score)),
        ad_vs_hc_acc=ad_hc_acc,
        ad_vs_hc_auc=ad_hc_auc,
        ftd_vs_hc_acc=ftd_hc_acc,
        ftd_vs_hc_auc=ftd_hc_auc,
        ad_vs_ftd_acc=ad_ftd_acc,
        ad_vs_ftd_auc=ad_ftd_auc,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/resting_stack_and_binary")
    args = parser.parse_args()

    arms = {name: load_arm(path, expr) for name, path, expr in SOURCES}
    ref_idx = arms["rest_conn_extra87"][KEY]
    for name, df in arms.items():
        pd.testing.assert_frame_equal(df[KEY], ref_idx)

    nested_blend, fold_weights = fit_nested_blend(arms["rest_conn_extra87"], arms["rest_bandpower"])
    nested_logit = fit_nested_logistic_stack(arms, ["rest_conn_extra87", "rest_bandpower"])
    nested_logit_3 = fit_nested_logistic_stack(arms, ["rest_conn_extra87", "rest_bandpower", "rest_spectral_extra87"])

    all_arms = {
        **arms,
        "rest_nested_blend_conn_bp": nested_blend,
        "rest_nested_logit_conn_bp": nested_logit,
        "rest_nested_logit_3models": nested_logit_3,
    }
    summary_df = pd.DataFrame([evaluate_decomposition(df, name) for name, df in all_arms.items()])

    comparisons = []
    for left, right in [
        ("rest_nested_blend_conn_bp", "rest_conn_extra87"),
        ("rest_nested_blend_conn_bp", "rest_bandpower"),
        ("rest_nested_logit_conn_bp", "rest_conn_extra87"),
        ("rest_nested_logit_3models", "rest_conn_extra87"),
    ]:
        comparisons.append(dict(comparison=f"{left}_minus_{right}", **paired_bootstrap_delta(all_arms[left], all_arms[right])))
    comp_df = pd.DataFrame(comparisons)

    stack_preds = pd.concat([
        nested_blend.assign(method="nested_blend_conn_bp"),
        nested_logit.assign(method="nested_logit_conn_bp"),
        nested_logit_3.assign(method="nested_logit_3models"),
    ], ignore_index=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.output_dir / "binary_and_multiclass_benchmarks.csv", index=False)
    comp_df.to_csv(args.output_dir / "paired_comparisons.csv", index=False)
    stack_preds.to_csv(args.output_dir / "resting_stack_predictions.csv", index=False)
    fold_weights.to_csv(args.output_dir / "resting_stack_fold_weights.csv", index=False)
    run_meta = dict(
        sources={name: path for name, path, _ in SOURCES},
        bootstrap_replicates=20000,
        bootstrap_seed=42,
        script_sha256=checksum(Path(__file__)),
    )
    (args.output_dir / "run.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    cols = ["model", "three_class_ba", "three_class_acc", "recall_AD", "recall_FTD", "recall_HC",
            "dem_vs_hc_ba", "dem_vs_hc_auc", "ad_vs_hc_acc", "ad_vs_hc_auc", "ftd_vs_hc_acc", "ftd_vs_hc_auc", "ad_vs_ftd_acc", "ad_vs_ftd_auc"]
    print(summary_df[cols].round(4).to_string(index=False))
    print("\nResting paired bootstrap comparisons:")
    print(comp_df.round(4).to_string(index=False))
    print("\nSelected fold weights (nested_blend_conn_bp):")
    print(fold_weights.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
