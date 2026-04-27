from pathlib import Path

import pandas as pd


ROOT = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = ROOT / "results" / "phase7_directional_profile_gradient.csv"

OUTPUT_CSV = ROOT / "results" / "phase7_prediction_v7.csv"
OUTPUT_SUMMARY = ROOT / "results" / "phase7_prediction_v7_summary.csv"


def to_bool_series(series):
    if series.dtype == object:
        return series.astype(str).str.lower().map({
            "true": True,
            "false": False,
        })
    return series


def v5_condition(row):
    return bool(row["predicted_explosive_v5"])


def mixed_sign_gradient(row):
    if pd.isna(row["positive_gradient_count"]) or pd.isna(row["negative_gradient_count"]):
        return True

    return (
        row["positive_gradient_count"] >= 1
        and row["negative_gradient_count"] >= 1
    )


def ring_one_cut_condition(row):
    """
    ring8_one_edge_removed:
    TP: min gradient = 0.000, max = 0.150
    FP: min gradient = 0.125, max = 0.275

    Difference:
    explosive case includes a neutral cut-probe gradient channel.
    """
    return (
        row["min_cut_to_probe_gradient"] <= 0.0
        and row["max_cut_to_probe_gradient"] > 0.0
    )


def topology_branch_condition(row):
    topology = row["topology_id"]

    if topology == "chain8_endpoint":
        return True

    if topology == "ring8_one_edge_removed":
        return ring_one_cut_condition(row)

    if topology == "ring8_two_edges_removed":
        return mixed_sign_gradient(row)

    return False


def predict_v7(row):
    return v5_condition(row) and topology_branch_condition(row)


def metrics(df, pred_col):
    tp = int(((df[pred_col] == True) & (df["actual_explosive"] == True)).sum())
    fp = int(((df[pred_col] == True) & (df["actual_explosive"] == False)).sum())
    tn = int(((df[pred_col] == False) & (df["actual_explosive"] == False)).sum())
    fn = int(((df[pred_col] == False) & (df["actual_explosive"] == True)).sum())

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
        "n_samples": len(df),
    }


def main():
    df = pd.read_csv(INPUT_CSV)

    df["actual_explosive"] = to_bool_series(df["actual_explosive"])
    df["predicted_explosive_v5"] = to_bool_series(df["predicted_explosive_v5"])

    df["mixed_sign_gradient_v7"] = df.apply(mixed_sign_gradient, axis=1)
    df["ring_one_cut_condition_v7"] = df.apply(
        lambda row: ring_one_cut_condition(row)
        if row["topology_id"] == "ring8_one_edge_removed"
        else False,
        axis=1,
    )
    df["topology_branch_condition_v7"] = df.apply(topology_branch_condition, axis=1)
    df["predicted_explosive_v7"] = df.apply(predict_v7, axis=1)

    summary = pd.DataFrame([{
        "model": "prediction_v7",
        "description": (
            "v5 rule with topology-specific gradient branch: "
            "chain pass-through, ring-one neutral+positive channel, "
            "ring-two mixed-sign gradient"
        ),
        **metrics(df, "predicted_explosive_v7"),
    }])

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_CSV, index=False)
    summary.to_csv(OUTPUT_SUMMARY, index=False)

    show_cols = [
        "topology_id",
        "validation_sample_id",
        "actual_explosive",
        "predicted_explosive_v5",
        "predicted_explosive_v7",
        "delta_abs_parity",
        "topology_branch_condition_v7",
        "ring_one_cut_condition_v7",
        "mixed_sign_gradient_v7",
        "positive_gradient_count",
        "negative_gradient_count",
        "mean_cut_to_probe_gradient",
        "max_cut_to_probe_gradient",
        "min_cut_to_probe_gradient",
        "probe_edge_weight_means",
        "cut_edge_weight_means",
        "cut_to_probe_weight_gradients",
    ]

    print("====================================")
    print("PHASE7 PREDICTION V7")
    print("====================================")
    print(f"Input  : {INPUT_CSV}")
    print(f"Output : {OUTPUT_CSV}")
    print(f"Summary: {OUTPUT_SUMMARY}")

    print("\n--- Metrics ---")
    print(summary.to_string(index=False))

    print("\n--- Predicted explosive samples ---")
    print(df[df["predicted_explosive_v7"] == True][show_cols].to_string(index=False))

    print("\n--- Missed explosive samples ---")
    print(df[
        (df["actual_explosive"] == True)
        & (df["predicted_explosive_v7"] == False)
    ][show_cols].to_string(index=False))

    print("\n--- False positive samples ---")
    print(df[
        (df["actual_explosive"] == False)
        & (df["predicted_explosive_v7"] == True)
    ][show_cols].to_string(index=False))


if __name__ == "__main__":
    main()