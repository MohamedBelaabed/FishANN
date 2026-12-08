"""SHAP interpretation of the full and reduced positive Hurdle regressors.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from scipy.stats import spearmanr

RANDOM_STATE = 42
N_BACKGROUND = 100
N_EXPLAIN = 300


def explain_model(model, background, observations, features):
    """Explain the pipeline's log1p-scale predictions on original inputs."""
    def predict(x):
        return model.predict(pd.DataFrame(x, columns=features))

    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.Explainer(predict, masker, algorithm="permutation",
                              feature_names=features)
    explanation = explainer(observations, max_evals=2 * len(features) + 1)
    values = np.asarray(explanation.values)
    if values.shape != (len(observations), len(features)) or not np.isfinite(values).all():
        raise ValueError("Unexpected or nonfinite SHAP values.")
    return explanation


def normalize_and_rank(table, value_column, normalized_column):
    total = table[value_column].sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("SHAP importance cannot be normalized: total is not positive and finite.")
    table[normalized_column] = table[value_column] / total
    table = table.sort_values(value_column, ascending=False).reset_index(drop=True)
    table["Rank"] = np.arange(1, len(table) + 1)
    return table


def individual_importance(values, features):
    table = pd.DataFrame({"Feature": features,
                          "Mean_abs_SHAP": np.mean(np.abs(values), axis=0)})
    return normalize_and_rank(table, "Mean_abs_SHAP", "Normalized_importance")


def group_mapping(clusters, representatives, full_features, reduced_features):
    mapping, rows = {}, []
    for cid, variables in enumerate(clusters, start=1):
        label = variables[0] if len(variables) == 1 else f"CorrGroup_{cid}"
        representative = representatives[cid]
        if representative not in variables or representative not in reduced_features:
            raise ValueError(f"Invalid representative for group {cid}.")
        for variable in variables:
            if variable in mapping:
                raise ValueError(f"Repeated group member: {variable}")
            mapping[variable] = label
        rows.append({"Group": label, "N_variables": len(variables),
                     "Variables": " | ".join(variables),
                     "Reduced_representative": representative})
    for variable in ["Latitude", "Longitude", "Mois", "month_sin", "month_cos"]:
        if variable in full_features or variable in reduced_features:
            mapping[variable] = variable
    if set(full_features) - mapping.keys() or set(reduced_features) - mapping.keys():
        raise ValueError("Some predictors have no group assignment.")
    if {mapping[f] for f in full_features} != {mapping[f] for f in reduced_features}:
        raise ValueError("Full and reduced models must represent the same groups.")
    return mapping, pd.DataFrame(rows)


def calculate_grouped_shap(values, features, mapping):
    """Sum signed attributions per observation before taking absolute means."""
    groups = {}
    for j, feature in enumerate(features):
        groups.setdefault(mapping[feature], []).append(j)
    rows = []
    for group, indices in groups.items():
        signed_sum = values[:, indices].sum(axis=1)
        rows.append({"Group": group, "N_features_in_model": len(indices),
                     "Mean_abs_group_SHAP": np.mean(np.abs(signed_sum))})
    return normalize_and_rank(pd.DataFrame(rows), "Mean_abs_group_SHAP",
                              "Normalized_group_importance")


def save_figures(comparison, explanations, observations, feature_sets, out):
    plot_df = comparison.sort_values("Normalized_group_importance_FULL", ascending=True)
    y = np.arange(len(plot_df))
    height = 0.38
    fig, ax = plt.subplots(figsize=(10, max(6, 0.45 * len(plot_df))))
    ax.barh(y - height / 2, plot_df["Normalized_group_importance_FULL"],
            height=height, label="Full model")
    ax.barh(y + height / 2, plot_df["Normalized_group_importance_REDUCED"],
            height=height, label="Reduced model")
    ax.set_yticks(y, plot_df["Group"])
    ax.set(xlabel="Normalized mean |group SHAP|", ylabel="Predictor group",
           title="Correlation-aware SHAP sensitivity: Full vs Reduced Hurdle MLP")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "SHAP_grouped_FULL_vs_REDUCED.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    for label in ("FULL", "REDUCED"):
        plt.figure()
        shap.summary_plot(explanations[label].values, observations[label],
                          feature_names=feature_sets[label], show=False, max_display=20)
        fig = plt.gcf()
        fig.tight_layout()
        fig.savefig(out / f"SHAP_summary_{label}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def run_shap_analysis(full_positive_regressor, reduced_positive_regressor,
                      FULL_FEATURES, REDUCED_FEATURES, clusters,
                      final_representatives, df_train, df_test, ENV_FEATURES,
                      REDUCED_ENV_FEATURES, OUTDIR):
    """Compare fitted regressors using the same positive background/test rows."""
    out = Path(OUTDIR) / "SHAP_full_vs_reduced"
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_STATE)
    full_features, reduced_features = list(FULL_FEATURES), list(REDUCED_FEATURES)
    if len(set(full_features)) != len(full_features) or len(set(reduced_features)) != len(reduced_features):
        raise ValueError("Duplicate predictors.")
    if not set(reduced_features).issubset(full_features):
        raise ValueError("Reduced predictors must be a subset of full predictors.")
    if not df_train.index.is_unique or not df_test.index.is_unique:
        raise ValueError("Training and test row indices must be unique.")
    if len(df_train.index.intersection(df_test.index)):
        raise ValueError("Training and test row indices overlap.")
    train_pos = df_train.loc[df_train["SA"] > 0].copy()
    test_pos = df_test.loc[df_test["SA"] > 0].copy()
    n_background = min(N_BACKGROUND, len(train_pos))
    n_explain = min(N_EXPLAIN, len(test_pos))
    if not n_background or not n_explain:
        raise ValueError("Positive training and test observations are required.")
    if n_background < N_BACKGROUND or n_explain < N_EXPLAIN:
    warnings.warn(
        "Insufficient positive observations for the requested SHAP sample sizes. "
        "Using available observations."
    )
    background_idx = train_pos.sample(n=n_background, random_state=RANDOM_STATE).index
    explain_idx = test_pos.sample(n=n_explain, random_state=RANDOM_STATE).index
    feature_sets = {"FULL": full_features, "REDUCED": reduced_features}
    models = {"FULL": full_positive_regressor, "REDUCED": reduced_positive_regressor}
    mapping, definitions = group_mapping(clusters, final_representatives,
                                         full_features, reduced_features)
    definitions.to_csv(out / "SHAP_correlation_group_definitions.csv", index=False)
    print(f"Positive training: {len(train_pos)} | Positive test: {len(test_pos)}")
    print(f"Background: {n_background} | Explained: {n_explain}")
    explanations, observations, grouped = {}, {}, {}
    # Preserve the original order of explanation: FULL then REDUCED.
    for label in ("FULL", "REDUCED"):
        features = feature_sets[label]
        background = train_pos.loc[background_idx, features].copy()
        observations[label] = test_pos.loc[explain_idx, features].copy()
        print(f"Calculating {label} SHAP ({len(features)} predictors)", flush=True)
        explanations[label] = explain_model(models[label], background,
                                            observations[label], features)
        values = explanations[label].values
        individual = individual_importance(values, features)
        individual.to_csv(out / f"SHAP_individual_{label}.csv", index=False)
        print(individual.head(15).to_string(index=False))
        grouped[label] = calculate_grouped_shap(values, features, mapping)
        grouped[label]["Model"] = label
        grouped[label].to_csv(out / f"SHAP_grouped_{label}.csv", index=False)

    cols = ["Group", "Normalized_group_importance", "Rank"]
    comparison = grouped["FULL"][cols].merge(grouped["REDUCED"][cols], on="Group",
                                             how="outer", suffixes=("_FULL", "_REDUCED"))
    comparison = comparison.fillna(0)
    f, r = "Normalized_group_importance_FULL", "Normalized_group_importance_REDUCED"
    comparison["Delta_importance_REDUCED_minus_FULL"] = comparison[r] - comparison[f]
    comparison = comparison.sort_values(f, ascending=False)
    comparison.to_csv(out / "TABLE_SHAP_group_stability_FULL_vs_REDUCED.csv", index=False)
    # Historical convention: retain groups with positive importance in both models.
    common = comparison.loc[(comparison[f] > 0) & (comparison[r] > 0)]
    if len(common) < 2 or common[f].nunique() < 2 or common[r].nunique() < 2:
        warnings.warn("Spearman correlation is undefined for insufficient or constant importance values.")
        rho, pvalue = np.nan, np.nan
    else:
        rho, pvalue = spearmanr(common[f], common[r])
    summary = pd.DataFrame([{
        "N_common_groups": len(common), "Spearman_rho": rho, "Spearman_p": pvalue,
        "Full_environmental_features": len(ENV_FEATURES),
        "Reduced_environmental_features": len(REDUCED_ENV_FEATURES),
        "Full_total_predictors": len(full_features),
        "Reduced_total_predictors": len(reduced_features),
    }])
    summary.to_csv(out / "SHAP_stability_summary.csv", index=False)
    save_figures(comparison, explanations, observations, feature_sets, out)
    print(f"Spearman rho = {rho:.3f}; p-value = {pvalue:.5f}; N groups = {len(common)}")
    print("SHAP analysis completed. Results saved in:", out)
    return summary


if __name__ == "__main__":
    # Compatibility with correlation.py
    required = ["full_positive_regressor", "reduced_positive_regressor",
                "FULL_FEATURES", "REDUCED_FEATURES", "clusters",
                "final_representatives", "df_train", "df_test", "ENV_FEATURES",
                "REDUCED_ENV_FEATURES", "OUTDIR"]
    missing = [name for name in required if name not in globals()]
    if missing:
        raise RuntimeError("Run correlation.py --shap first. Missing: " + ", ".join(missing))
    run_shap_analysis(**{name: globals()[name] for name in required})
