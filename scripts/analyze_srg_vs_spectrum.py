from pathlib import Path

import numpy as np
import pandas as pd


PHASE7_DIR = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = PHASE7_DIR / "spectra" / "phase7_spectrum_summary.csv"
OUTPUT_CSV = PHASE7_DIR / "results" / "phase7_srg_spectrum_correlation_summary.csv"
OUTPUT_GROUP_CSV = PHASE7_DIR / "results" / "phase7_explosive_vs_nonexplosive_summary.csv"


TARGET_COLS = [
    "delta_abs_parity",
    "before_lambda2",
    "after_lambda2",
    "delta_lambda2",
    "before_lambda_max",
    "after_lambda_max",
    "delta_lambda_max",
    "before_spectral_entropy",
    "after_spectral_entropy",
    "delta_spectral_entropy",
    "before_eigenvalue_variance",
    "after_eigenvalue_variance",
    "delta_eigenvalue_variance",
    "before_eigenvalue_spread",
    "after_eigenvalue_spread",
    "delta_eigenvalue_spread",
    "before_zero_eigenvalue_multiplicity",
    "after_zero_eigenvalue_multiplicity",
    "delta_zero_eigenvalue_multiplicity",
    "largest_component_size",
    "component_balance_score",
    "edge_index_span",
]


def corr_pair(df, x, y):
    sub = df[[x, y]].dropna()

    if len(sub) < 3:
        return np.nan

    if sub[x].nunique() <= 1 or sub[y].nunique() <= 1:
        return np.nan

    return float(sub[x].corr(sub[y], method="pearson"))


def group_summary(df, cols):
    rows = []

    for col in cols:
        if col not in df.columns:
            continue

        explosive = df[df["is_explosive"] == True][col].dropna()
        non = df[df["is_explosive"] == False][col].dropna()

        rows.append({
            "feature": col,
            "explosive_mean": explosive.mean() if len(explosive) else np.nan,
            "non_explosive_mean": non.mean() if len(non) else np.nan,
            "mean_difference_explosive_minus_non": (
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


def main():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    # boolが文字列で読まれた場合の保険
    if df["is_explosive"].dtype == object:
        df["is_explosive"] = df["is_explosive"].astype(str).str.lower().map({
            "true": True,
            "false": False,
        })

    available_cols = [c for c in TARGET_COLS if c in df.columns]

    rows = []

    for col in available_cols:
        if col == "delta_abs_parity":
            continue

        rows.append({
            "target": "delta_abs_parity",
            "feature": col,
            "pearson_corr": corr_pair(df, col, "delta_abs_parity"),
            "feature_min": df[col].min(),
            "feature_max": df[col].max(),
            "feature_mean": df[col].mean(),
            "feature_std": df[col].std(),
        })

    corr_df = pd.DataFrame(rows)
    corr_df = corr_df.sort_values(
        by="pearson_corr",
        key=lambda s: s.abs(),
        ascending=False
    )

    corr_df.to_csv(OUTPUT_CSV, index=False)

    group_df = group_summary(df, available_cols)
    group_df.to_csv(OUTPUT_GROUP_CSV, index=False)

    explosive_df = df[df["is_explosive"] == True].copy()

    print("====================================")
    print("PHASE7 SRG / SPECTRUM ANALYSIS")
    print("====================================")
    print(f"Input              : {INPUT_CSV}")
    print(f"Correlation output : {OUTPUT_CSV}")
    print(f"Group output       : {OUTPUT_GROUP_CSV}")
    print(f"Rows               : {len(df)}")
    print(f"Explosive samples  : {len(explosive_df)}")

    print("\n--- Explosive samples ---")
    show_cols = [
        "topology_id",
        "sample_id",
        "delta_abs_parity",
        "before_lambda2",
        "after_lambda2",
        "delta_lambda2",
        "before_spectral_entropy",
        "after_spectral_entropy",
        "delta_spectral_entropy",
        "largest_component_size",
        "component_balance_score",
    ]
    show_cols = [c for c in show_cols if c in df.columns]
    print(explosive_df[show_cols].to_string(index=False))

    print("\n--- Top correlations with delta_abs_parity ---")
    print(corr_df.head(12).to_string(index=False))

    print("\n--- Explosive vs non-explosive mean differences ---")
    print(group_df.sort_values(
        by="mean_difference_explosive_minus_non",
        key=lambda s: s.abs(),
        ascending=False
    ).head(12).to_string(index=False))


if __name__ == "__main__":
    main()