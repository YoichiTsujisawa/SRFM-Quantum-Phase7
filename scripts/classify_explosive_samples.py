from pathlib import Path

import pandas as pd


PHASE7_DIR = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = PHASE7_DIR / "spectra" / "phase7_spectrum_summary.csv"

OUTPUT_CSV = PHASE7_DIR / "results" / "phase7_explosive_rule_classification.csv"
OUTPUT_SUMMARY = PHASE7_DIR / "results" / "phase7_explosive_rule_summary.csv"


def predict_rule(row):
    """
    Phase7-C initial rule:

    Explosion candidate if:
    1. largest_component_size is intermediate: 3 or 4
    2. fragmentation increase is strong: delta_zero_eigenvalue_multiplicity == 2
    3. after spectral entropy remains in intermediate range: 1.85 <= H <= 2.20
    """

    cond_largest = row["largest_component_size"] in [3, 4]
    cond_frag = row["delta_zero_eigenvalue_multiplicity"] == 2
    cond_entropy = 1.85 <= row["after_spectral_entropy"] <= 2.20

    return cond_largest and cond_frag and cond_entropy


def main():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)

    if df["is_explosive"].dtype == object:
        df["is_explosive"] = df["is_explosive"].astype(str).str.lower().map({
            "true": True,
            "false": False,
        })

    df["predicted_explosive_rule_v1"] = df.apply(predict_rule, axis=1)

    tp = int(((df["predicted_explosive_rule_v1"] == True) & (df["is_explosive"] == True)).sum())
    fp = int(((df["predicted_explosive_rule_v1"] == True) & (df["is_explosive"] == False)).sum())
    tn = int(((df["predicted_explosive_rule_v1"] == False) & (df["is_explosive"] == False)).sum())
    fn = int(((df["predicted_explosive_rule_v1"] == False) & (df["is_explosive"] == True)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    accuracy = (tp + tn) / len(df) if len(df) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    summary = pd.DataFrame([{
        "rule": "largest_component_size in [3,4] AND delta_zero_eigenvalue_multiplicity == 2 AND 1.85 <= after_spectral_entropy <= 2.20",
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "f1": f1,
    }])

    df.to_csv(OUTPUT_CSV, index=False)
    summary.to_csv(OUTPUT_SUMMARY, index=False)

    print("====================================")
    print("PHASE7-C EXPLOSIVE RULE CLASSIFICATION")
    print("====================================")
    print(f"Input  : {INPUT_CSV}")
    print(f"Output : {OUTPUT_CSV}")
    print(f"Summary: {OUTPUT_SUMMARY}")

    print("\n--- Confusion matrix ---")
    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"TN: {tn}")
    print(f"FN: {fn}")

    print("\n--- Metrics ---")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"F1       : {f1:.4f}")

    print("\n--- Predicted explosive samples ---")
    show_cols = [
        "topology_id",
        "sample_id",
        "is_explosive",
        "predicted_explosive_rule_v1",
        "delta_abs_parity",
        "largest_component_size",
        "delta_zero_eigenvalue_multiplicity",
        "after_spectral_entropy",
        "before_lambda2",
        "delta_lambda2",
        "component_balance_score",
    ]
    show_cols = [c for c in show_cols if c in df.columns]

    print(df[df["predicted_explosive_rule_v1"] == True][show_cols].to_string(index=False))

    print("\n--- Missed explosive samples ---")
    print(df[
        (df["is_explosive"] == True)
        & (df["predicted_explosive_rule_v1"] == False)
    ][show_cols].to_string(index=False))

    print("\n--- False positive samples ---")
    print(df[
        (df["is_explosive"] == False)
        & (df["predicted_explosive_rule_v1"] == True)
    ][show_cols].to_string(index=False))


if __name__ == "__main__":
    main()