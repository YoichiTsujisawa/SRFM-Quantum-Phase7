from pathlib import Path

import pandas as pd


PHASE7_DIR = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = PHASE7_DIR / "results" / "phase7_with_probe_geometry_features.csv"

OUTPUT_CSV = PHASE7_DIR / "results" / "phase7_prediction_v3.csv"
OUTPUT_SUMMARY = PHASE7_DIR / "results" / "phase7_prediction_v3_summary.csv"


def spectral_component_basin(row):
    """
    Candidate basin:
    Intermediate fragmentation + non-collapsed spectral entropy.
    """

    return (
        row["largest_component_size"] in [3, 4]
        and row["delta_zero_eigenvalue_multiplicity"] == 2
        and 1.85 <= row["after_spectral_entropy"] <= 2.20
    )


def topology_conditioned_probe_rule(row):
    """
    Phase7 geometry rule:

    chain8_endpoint:
        explosion near probe distance 2

    ring8_one_edge_removed:
        explosion near probe distance 4

    ring8_two_edges_removed:
        explosion near probe distance 3

    Other topologies:
        no prediction yet
    """

    topology = str(row["topology_id"])
    d = row["probe_pair_distance"]

    if topology == "chain8_endpoint":
        return d == 2

    if topology == "ring8_one_edge_removed":
        return d == 4

    if topology == "ring8_two_edges_removed":
        return d == 3

    return False


def predict_v3(row):
    return spectral_component_basin(row) and topology_conditioned_probe_rule(row)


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

    df["spectral_component_basin"] = df.apply(spectral_component_basin, axis=1)
    df["topology_conditioned_probe_match"] = df.apply(
        topology_conditioned_probe_rule,
        axis=1,
    )
    df["predicted_explosive_v3"] = df.apply(predict_v3, axis=1)

    m = metrics(df, "predicted_explosive_v3")

    summary = pd.DataFrame([{
        "model": "prediction_v3",
        "description": (
            "spectral_component_basin AND topology_conditioned_probe_distance"
        ),
        **m,
    }])

    df.to_csv(OUTPUT_CSV, index=False)
    summary.to_csv(OUTPUT_SUMMARY, index=False)

    show_cols = [
        "topology_id",
        "sample_id",
        "is_explosive",
        "predicted_explosive_v3",
        "delta_abs_parity",
        "spectral_component_basin",
        "topology_conditioned_probe_match",
        "probe_pair_distance",
        "largest_component_size",
        "delta_zero_eigenvalue_multiplicity",
        "after_spectral_entropy",
        "component_balance_score",
        "before_lambda2",
        "delta_lambda2",
    ]

    print("====================================")
    print("PHASE7 PREDICTION V3")
    print("====================================")
    print(f"Input  : {INPUT_CSV}")
    print(f"Output : {OUTPUT_CSV}")
    print(f"Summary: {OUTPUT_SUMMARY}")

    print("\n--- Prediction metrics ---")
    print(summary.to_string(index=False))

    print("\n--- Predicted explosive samples ---")
    print(df[df["predicted_explosive_v3"] == True][show_cols].to_string(index=False))

    print("\n--- Missed explosive samples ---")
    print(df[
        (df["is_explosive"] == True)
        & (df["predicted_explosive_v3"] == False)
    ][show_cols].to_string(index=False))

    print("\n--- False positive samples ---")
    print(df[
        (df["is_explosive"] == False)
        & (df["predicted_explosive_v3"] == True)
    ][show_cols].to_string(index=False))


if __name__ == "__main__":
    main()