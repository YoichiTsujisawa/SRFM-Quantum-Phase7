from pathlib import Path

import numpy as np
import pandas as pd


PHASE7_DIR = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = PHASE7_DIR / "results" / "phase7_with_probe_geometry_features.csv"

OUTPUT_CORR = PHASE7_DIR / "results" / "phase7_probe_geometry_correlation_summary.csv"
OUTPUT_GROUP = PHASE7_DIR / "results" / "phase7_probe_geometry_explosive_group_summary.csv"
OUTPUT_BY_TOPOLOGY = PHASE7_DIR / "results" / "phase7_probe_geometry_by_topology_summary.csv"


FEATURES = [
    "probe_pair_distance",
    "probe_index_span",
    "min_cut_probe_distance",
    "max_cut_probe_distance",
    "mean_cut_probe_distance",
    "probe_edge_count",
    "cut_edge_count",
    "largest_component_size",
    "component_balance_score",
    "after_spectral_entropy",
    "delta_spectral_entropy",
    "before_lambda2",
    "delta_lambda2",
]


def corr_pair(df, x, y):
    sub = df[[x, y]].dropna()

    if len(sub) < 3:
        return np.nan

    if sub[x].nunique() <= 1 or sub[y].nunique() <= 1:
        return np.nan

    return float(sub[x].corr(sub[y], method="pearson"))


def summarize_explosive_groups(df, features):
    rows = []

    for feature in features:
        if feature not in df.columns:
            continue

        explosive = df[df["is_explosive"] == True][feature].dropna()
        non = df[df["is_explosive"] == False][feature].dropna()

        rows.append({
            "feature": feature,
            "explosive_mean": explosive.mean() if len(explosive) else np.nan,
            "non_explosive_mean": non.mean() if len(non) else np.nan,
            "difference_explosive_minus_non": (
                explosive.mean() - non.mean()
                if len(explosive) and len(non)
                else np.nan
            ),
            "explosive_min": explosive.min() if len(explosive) else np.nan,
            "explosive_max": explosive.max() if len(explosive) else np.nan,
            "non_explosive_min": non.min() if len(non) else np.nan,
            "non_explosive_max": non.max() if len(non) else np.nan,
        })

    return pd.DataFrame(rows)


def summarize_by_topology(df):
    rows = []

    group_cols = ["topology_id", "probe_pair_distance"]

    grouped = df.groupby(group_cols, dropna=False)

    for (topology_id, probe_distance), g in grouped:
        rows.append({
            "topology_id": topology_id,
            "probe_pair_distance": probe_distance,
            "n": len(g),
            "explosive_count": int(g["is_explosive"].sum()),
            "explosive_rate": float(g["is_explosive"].mean()),
            "delta_abs_parity_mean": float(g["delta_abs_parity"].mean()),
            "delta_abs_parity_max": float(g["delta_abs_parity"].max()),
            "delta_abs_parity_min": float(g["delta_abs_parity"].min()),
            "largest_component_size_mean": float(g["largest_component_size"].mean()),
            "after_spectral_entropy_mean": float(g["after_spectral_entropy"].mean()),
            "component_balance_score_mean": float(g["component_balance_score"].mean()),
        })

    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(INPUT_CSV)

    if df["is_explosive"].dtype == object:
        df["is_explosive"] = df["is_explosive"].astype(str).str.lower().map({
            "true": True,
            "false": False,
        })

    available = [c for c in FEATURES if c in df.columns]

    corr_rows = []
    for feature in available:
        corr_rows.append({
            "target": "delta_abs_parity",
            "feature": feature,
            "pearson_corr": corr_pair(df, feature, "delta_abs_parity"),
            "feature_min": df[feature].min(skipna=True),
            "feature_max": df[feature].max(skipna=True),
            "feature_mean": df[feature].mean(skipna=True),
            "feature_std": df[feature].std(skipna=True),
        })

    corr_df = pd.DataFrame(corr_rows)
    corr_df = corr_df.sort_values(
        by="pearson_corr",
        key=lambda s: s.abs(),
        ascending=False,
    )

    group_df = summarize_explosive_groups(df, available)
    group_df = group_df.sort_values(
        by="difference_explosive_minus_non",
        key=lambda s: s.abs(),
        ascending=False,
    )

    topology_df = summarize_by_topology(df)
    topology_df = topology_df.sort_values(
        by=["topology_id", "probe_pair_distance"],
        ascending=[True, True],
    )

    OUTPUT_CORR.parent.mkdir(parents=True, exist_ok=True)

    corr_df.to_csv(OUTPUT_CORR, index=False)
    group_df.to_csv(OUTPUT_GROUP, index=False)
    topology_df.to_csv(OUTPUT_BY_TOPOLOGY, index=False)

    print("====================================")
    print("PHASE7 PROBE GEOMETRY RESPONSE ANALYSIS")
    print("====================================")
    print(f"Input       : {INPUT_CSV}")
    print(f"Correlation : {OUTPUT_CORR}")
    print(f"Group       : {OUTPUT_GROUP}")
    print(f"By topology : {OUTPUT_BY_TOPOLOGY}")

    print("\n--- Top geometry/spectral correlations with delta_abs_parity ---")
    print(corr_df.head(15).to_string(index=False))

    print("\n--- Explosive vs non-explosive geometry differences ---")
    print(group_df.head(15).to_string(index=False))

    print("\n--- Response by topology and probe distance ---")
    print(topology_df.to_string(index=False))

    print("\n--- Explosive samples geometry ---")
    show_cols = [
        "topology_id",
        "sample_id",
        "delta_abs_parity",
        "probe_edges",
        "cut_edges",
        "probe_pair_distance",
        "min_cut_probe_distance",
        "mean_cut_probe_distance",
        "largest_component_size",
        "component_balance_score",
        "after_spectral_entropy",
    ]
    show_cols = [c for c in show_cols if c in df.columns]

    print(df[df["is_explosive"] == True][show_cols].to_string(index=False))


if __name__ == "__main__":
    main()