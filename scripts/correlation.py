"""Correlation-aware sensitivity analysis for the sardine Hurdle MLP."""


import argparse
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
)

from workflow import load_data, ENV, mlp

RANDOM_STATE = 42
CORR_THRESHOLD = 0.80
MIN_PERIODS = 100
SPATIOTEMPORAL_FEATURES = [
    "Latitude", "Longitude", "Mois", "month_sin", "month_cos"
]


def correlation_groups(corr, features):
    strong_pairs = []
    adjacency = {v: set() for v in features}
    for i, v1 in enumerate(features):
        for v2 in features[i + 1:]:
            r = corr.loc[v1, v2]
            if pd.notna(r) and abs(r) >= CORR_THRESHOLD:
                strong_pairs.append({"Variable_1": v1, "Variable_2": v2,
                                     "Pearson_r": r, "Abs_r": abs(r)})
                adjacency[v1].add(v2)
                adjacency[v2].add(v1)

    visited = set()
    clusters = []
    # Preserve the original environmental order and group numbering.
    for variable in features:
        if variable in visited:
            continue
        stack = [variable]
        component = []
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            component.append(current)
            for neighbour in adjacency[current]:
                if neighbour not in visited:
                    stack.append(neighbour)
        clusters.append(sorted(component))
    pairs = pd.DataFrame(strong_pairs, columns=[
        "Variable_1", "Variable_2", "Pearson_r", "Abs_r"
    ]).sort_values("Abs_r", ascending=False)
    return pairs, clusters


def select_representatives(corr, clusters, df_train):
    representatives = {}
    rows = []
    for cid, variables in enumerate(clusters, start=1):
        if len(variables) == 1:
            representative = variables[0]
        else:
            scores = []
            for variable in variables:
                values = [abs(corr.loc[variable, x]) for x in variables
                          if x != variable and pd.notna(corr.loc[variable, x])]
                scores.append({
                    "Variable": variable,
                    "Mean_abs_corr_inside_cluster": np.mean(values),
                    "Missing_rate": df_train[variable].isna().mean(),
                })
            score_df = pd.DataFrame(scores).sort_values(
                ["Mean_abs_corr_inside_cluster", "Missing_rate"],
                ascending=[False, True],
            )
            representative = score_df.iloc[0]["Variable"]
        representatives[cid] = representative
        rows.append({"Cluster": cid, "N_variables": len(variables),
                     "Variables": " | ".join(variables),
                     "Suggested_representative": representative,
                     "Final_representative": representative})
    return representatives, pd.DataFrame(rows)


def regression_metrics(y_log, y_raw, pred_log, pred_raw):
    """Evaluate predictions on the log1p and original NASC scales."""
    return {
        "R2_log": r2_score(y_log, pred_log),
        "MAE_log": mean_absolute_error(y_log, pred_log),
        "RMSE_log": np.sqrt(mean_squared_error(y_log, pred_log)),
        "R2_raw": r2_score(y_raw, pred_raw),
        "MAE_raw": mean_absolute_error(y_raw, pred_raw),
        "RMSE_raw": np.sqrt(mean_squared_error(y_raw, pred_raw)),
    }


def run_hurdle(df_train, df_test, features, feature_set_name):
    """Fit occurrence and positive-density MLPs on a shared partition."""
    X_train = df_train[features].copy()
    X_test = df_test[features].copy()
    y_train_sa = df_train["SA"].to_numpy()
    y_test_sa = df_test["SA"].to_numpy()
    y_train_log = df_train["SA_log"].to_numpy()
    y_test_log = df_test["SA_log"].to_numpy()
    y_train_bin = df_train["Presence"].to_numpy()
    y_test_bin = df_test["Presence"].to_numpy()
    pos_train = y_train_sa > 0
    pos_test = y_test_sa > 0
    if np.unique(y_train_bin).size != 2 or np.unique(y_test_bin).size != 2:
        raise ValueError("Both training and test partitions must contain both classes.")
    if pos_test.sum() < 2:
        raise ValueError("At least two positive test observations are required for R2.")

    # StandardScaler and MLPClassifier are fitted on training rows only.
    clf = mlp(True)
    clf.fit(X_train, y_train_bin)
    p_test = clf.predict_proba(X_test)[:, 1]
    pred_class = (p_test >= 0.5).astype(int)

    # The regression pipeline is fitted exclusively on positive training rows.
    reg = mlp()
    reg.fit(X_train.loc[pos_train], y_train_log[pos_train])
    pred_log_positive = reg.predict(X_test)
    pred_sa_positive = np.clip(np.expm1(pred_log_positive), 0, None)
    pred_sa_hard = np.where(pred_class == 1, pred_sa_positive, 0)
    pred_sa_soft = p_test * pred_sa_positive
    pred_log_hard = np.log1p(pred_sa_hard)
    pred_log_soft = np.log1p(pred_sa_soft)

    results = []
    for name, pred_log, pred_sa in [
        ("Hurdle_hard", pred_log_hard, pred_sa_hard),
        ("Hurdle_soft", pred_log_soft, pred_sa_soft),
    ]:
        results.append({"FeatureSet": feature_set_name, "Model": name,
                        "N_predictors": len(features),
                        **regression_metrics(y_test_log, y_test_sa, pred_log, pred_sa)})
    results.append({"FeatureSet": feature_set_name, "Model": "Positive_regressor",
                    "N_predictors": len(features), **regression_metrics(
                        y_test_log[pos_test], y_test_sa[pos_test],
                        pred_log_positive[pos_test], pred_sa_positive[pos_test])})

    classification = {
        "FeatureSet": feature_set_name, "N_predictors": len(features),
        "Accuracy": accuracy_score(y_test_bin, pred_class),
        "Precision": precision_score(y_test_bin, pred_class, zero_division=0),
        "Recall": recall_score(y_test_bin, pred_class, zero_division=0),
        "F1": f1_score(y_test_bin, pred_class, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test_bin, p_test),
        "PR_AUC": average_precision_score(y_test_bin, p_test),
    }
    return pd.DataFrame(results), pd.DataFrame([classification]), reg, clf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="Authorized merged acoustic–environmental CSV")
    parser.add_argument("--sep", default=",")
    parser.add_argument("--decimal", default=".")
    parser.add_argument("--out", default="outputs/correlation")
    parser.add_argument("--shap", action="store_true")
    args = parser.parse_args()
    np.random.seed(RANDOM_STATE)
    OUTDIR = args.out
    os.makedirs(OUTDIR, exist_ok=True)
    df = load_data(args.data, args.sep, args.decimal)
    ENV_FEATURES = ENV.copy()
    FULL_FEATURES = SPATIOTEMPORAL_FEATURES + ENV_FEATURES
    if len(ENV_FEATURES) != 36 or len(set(FULL_FEATURES)) != 41:
        raise ValueError("Expected 36 environmental and 41 distinct total predictors.")
    missing = set(FULL_FEATURES + ["SA", "SA_log", "Presence"]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # One partition is shared by full/reduced models and SHAP.
    idx_train, idx_test = train_test_split(
        np.arange(len(df)), test_size=0.20, random_state=RANDOM_STATE
    )
    df_train = df.iloc[idx_train].copy()
    df_test = df.iloc[idx_test].copy()
    print(f"Train = {len(df_train)} | Test = {len(df_test)}")
    if len(df_train) < MIN_PERIODS:
        raise ValueError("Insufficient training observations for correlation analysis.")
    corr = df_train[ENV_FEATURES].corr(method="pearson", min_periods=MIN_PERIODS)
    corr.to_csv(os.path.join(OUTDIR, "training_environmental_correlation_matrix.csv"))
    strong_pairs_df, clusters = correlation_groups(corr, ENV_FEATURES)
    strong_pairs_df.to_csv(os.path.join(OUTDIR, "strong_correlated_pairs_r080.csv"), index=False)
    final_representatives, cluster_final_df = select_representatives(corr, clusters, df_train)
    cluster_table = cluster_final_df.drop(columns="Final_representative").copy()
    cluster_table["Strongly_correlated_cluster"] = cluster_table["N_variables"] > 1
    cluster_table = cluster_table.sort_values(
        ["Strongly_correlated_cluster", "N_variables"], ascending=[False, False]
    )
    cluster_table.to_csv(os.path.join(OUTDIR, "correlation_clusters_r080.csv"), index=False)
    cluster_final_df.to_csv(os.path.join(OUTDIR, "TABLE_correlation_groups_final.csv"), index=False)

    REDUCED_ENV_FEATURES = list(final_representatives.values())
    REDUCED_FEATURES = SPATIOTEMPORAL_FEATURES + REDUCED_ENV_FEATURES
    print(f"Environmental predictors: {len(ENV_FEATURES)} -> {len(REDUCED_ENV_FEATURES)}")
    print(f"Total predictors: {len(FULL_FEATURES)} -> {len(REDUCED_FEATURES)}")
    print("Retained environmental predictors:", ", ".join(REDUCED_ENV_FEATURES))
    if len(REDUCED_ENV_FEATURES) != 18:
    warnings.warn(
        f"Expected 18 environmental predictors, "
        f"but obtained {len(REDUCED_ENV_FEATURES)}."
    )
    full_reg_results, full_clf_results, full_positive_regressor, full_classifier = (
        run_hurdle(df_train, df_test, FULL_FEATURES, "FULL")
    )
    reduced_reg_results, reduced_clf_results, reduced_positive_regressor, reduced_classifier = (
        run_hurdle(df_train, df_test, REDUCED_FEATURES, "REDUCED")
    )
    reg_compare = pd.concat([full_reg_results, reduced_reg_results], ignore_index=True)
    clf_compare = pd.concat([full_clf_results, reduced_clf_results], ignore_index=True)
    reg_compare.to_csv(os.path.join(OUTDIR, "TABLE_full_vs_reduced_regression.csv"), index=False)
    clf_compare.to_csv(os.path.join(OUTDIR, "TABLE_full_vs_reduced_classification.csv"), index=False)

    # Preserve the original reduced-minus-full comparison metrics.
    delta_rows = []
    for model_name in reg_compare["Model"].unique():
        a = reg_compare[(reg_compare.Model == model_name) & (reg_compare.FeatureSet == "FULL")].iloc[0]
        b = reg_compare[(reg_compare.Model == model_name) & (reg_compare.FeatureSet == "REDUCED")].iloc[0]
        delta_rows.append({"Model": model_name, **{
            f"Delta_{metric}": b[metric] - a[metric]
            for metric in ["R2_log", "MAE_log", "RMSE_log", "R2_raw"]
        }})
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(os.path.join(OUTDIR, "TABLE_delta_full_vs_reduced.csv"), index=False)
    print(reg_compare.to_string(index=False))
    print(clf_compare.to_string(index=False))
    print(delta_df.to_string(index=False))

    if args.shap:
        source = Path(__file__).with_name("shap_analysis.py")
        namespace = dict(globals())
        namespace.update(locals())
        exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), namespace)
    print("Analysis completed. Results saved in:", OUTDIR)


if __name__ == "__main__":
    main()
