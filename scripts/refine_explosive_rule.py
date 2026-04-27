from pathlib import Path

import pandas as pd


PHASE7_DIR = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = PHASE7_DIR / "spectra" / "phase7_spectrum_summary.csv"
OUTPUT_CSV = PHASE7_DIR / "results" / "phase7_explosive_rule_refined.csv"
OUTPUT_SUMMARY = PHASE7_DIR / "results" / "phase7_explosive_rule_refined_summary.csv"


def rule_v1(row):
    return (
        row["largest_component_size"] in [3, 4]
        and row["delta_zero_eigenvalue_multiplicity"] == 2
        and 1.85 <= row["after_spectral_entropy"] <= 2.20
    )


def rule_v2(row):
    """
    Refined rule:

    v1 condition
    +
    remove neutral / weak-response uniform fragmentation zones.

    Interpretation:
    explosive response occurs in intermediate fragmentation,
    but not all intermediate fragmentation is explosive.
    Suppression-like cases often sit near component balance values
    that behave as structurally neutral partitions.
    """

    if not rule_v1(row):
        return False

    balance = row["component_balance_score"]
    entropy = row["after_spectral_entropy"]
    largest = row["largest_component_size"]

    # Strong known explosive basin:
    # largest component 3 and entropy still high enough
    cond_basin_a = (
        largest == 3
        and 1.85 <= entropy <= 2.18
    )

    # Secondary explosive basin:
    # largest component 4, but only when partition is strongly asymmetric.
    cond_basin_b = (
        largest == 4
        and balance <= 0.30
        and 2.00 <= entropy <= 2.10
    )

    return cond_basin_a or cond_basin_b


def metrics(df, pred_col):
    tp = int(((df[pred_col] == True) & (df["is_explosive"] == True)).sum())
    fp = int(((df[pred_col] == True) & (df["is_explosive"] == False)).sum())
    tn = int(((df[pred_col] == False) & (df["is_explosive"] == False)).sum())
    fn = int(((df[pred_col] == False) & (df["is_explosive"] == True)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    accuracy = (tp + tn) / len(df) if len(df) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "f1": f1,
    }


def main():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    if df["is_explosive"].dtype == object:
        df["is_explosive"] = df["is_explosive"].astype(str).str.lower().map({
            "true": True,
            "false": False,
        })

    df["predicted_explosive_rule_v1"] = df.apply(rule_v1, axis=1)
    df["predicted_explosive_rule_v2"] = df.apply(rule_v2, axis=1)

    m1 = metrics(df, "predicted_explosive_rule_v1")
    m2 = metrics(df, "predicted_explosive_rule_v2")

    summary = pd.DataFrame([
        {
            "rule": "v1",
            "description": "largest_component_size in [3,4] AND delta_zero_eigenvalue_multiplicity == 2 AND 1.85 <= after_spectral_entropy <= 2.20",
            **m1,
        },
        {
            "rule": "v2",
            "description": "(largest=3 AND 1.85<=entropy<=2.18) OR (largest=4 AND balance<=0.30 AND 2.00<=entropy<=2.10), under v1",
            **m2,
        },
    ])

    df.to_csv(OUTPUT_CSV, index=False)
    summary.to_csv(OUTPUT_SUMMARY, index=False)

    show_cols = [
        "topology_id",
        "sample_id",
        "is_explosive",
        "predicted_explosive_rule_v1",
        "predicted_explosive_rule_v2",
        "delta_abs_parity",
        "largest_component_size",
        "delta_zero_eigenvalue_multiplicity",
        "after_spectral_entropy",
        "component_balance_score",
        "before_lambda2",
        "delta_lambda2",
    ]

    print("====================================")
    print("PHASE7-D RULE REFINEMENT")
    print("====================================")
    print(f"Input  : {INPUT_CSV}")
    print(f"Output : {OUTPUT_CSV}")
    print(f"Summary: {OUTPUT_SUMMARY}")

    print("\n--- Rule comparison ---")
    print(summary.to_string(index=False))

    print("\n--- Rule v2 predicted explosive samples ---")
    print(df[df["predicted_explosive_rule_v2"] == True][show_cols].to_string(index=False))

    print("\n--- Rule v2 missed explosive samples ---")
    print(df[
        (df["is_explosive"] == True)
        & (df["predicted_explosive_rule_v2"] == False)
    ][show_cols].to_string(index=False))

    print("\n--- Rule v2 false positive samples ---")
    print(df[
        (df["is_explosive"] == False)
        & (df["predicted_explosive_rule_v2"] == True)
    ][show_cols].to_string(index=False))


if __name__ == "__main__":
    main()