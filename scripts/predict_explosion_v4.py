from pathlib import Path
import ast

import pandas as pd


ROOT = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = ROOT / "results" / "phase7_f_local_geometry_features.csv"

OUTPUT_CSV = ROOT / "results" / "phase7_prediction_v4.csv"
OUTPUT_SUMMARY = ROOT / "results" / "phase7_prediction_v4_summary.csv"

EXPLOSION_THRESHOLD = 0.20


def is_nan(x):
    return pd.isna(x)


def parse_largest_component_size(value):
    sizes = ast.literal_eval(str(value))
    return max(sizes) if sizes else 0


def local_extremal_condition(row):
    probe_dist = row["probe_edge_graph_distance_before"]
    cut_probe_dist = row["min_cut_probe_graph_distance_before"]

    cond_probe_local = (
        not is_nan(probe_dist)
        and probe_dist <= 1
    )

    cond_cut_local = (
        not is_nan(cut_probe_dist)
        and cut_probe_dist <= 0
    )

    return cond_probe_local or cond_cut_local


def topology_specific_filter(row):
    topology = row["topology_id"]

    if topology == "chain8_endpoint":
        return (
            row["probe_edge_graph_distance_before"] == 1
            and row["largest_component_size"] == 3
        )

    if topology == "ring8_one_edge_removed":
        return (
            row["probe_edge_graph_distance_before"] == 0
            and row["min_cut_probe_graph_distance_before"] >= 2
        )

    if topology == "ring8_two_edges_removed":
        return (
            row["min_cut_probe_graph_distance_before"] == 0
            and row["probe_edge_graph_distance_before"] == 2
        )

    return False


def predict_v4(row):
    return local_extremal_condition(row) and topology_specific_filter(row)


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
        "threshold": EXPLOSION_THRESHOLD,
        "n_samples": len(df),
    }


def main():
    df = pd.read_csv(INPUT_CSV)

    if df["actual_explosive"].dtype == object:
        df["actual_explosive"] = df["actual_explosive"].astype(str).str.lower().map({
            "true": True,
            "false": False,
        })

    # Recompute largest component size from local geometry output
    df["largest_component_size"] = df["after_component_sizes_recomputed"].apply(
        parse_largest_component_size
    )

    df["local_extremal_condition_v4"] = df.apply(local_extremal_condition, axis=1)
    df["topology_specific_filter_v4"] = df.apply(topology_specific_filter, axis=1)
    df["predicted_explosive_v4"] = df.apply(predict_v4, axis=1)

    summary = pd.DataFrame([{
        "model": "prediction_v4",
        "description": "local extremal geometry + topology-specific local filter",
        **metrics(df, "predicted_explosive_v4"),
    }])

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_CSV, index=False)
    summary.to_csv(OUTPUT_SUMMARY, index=False)

    show_cols = [
        "topology_id",
        "validation_sample_id",
        "actual_explosive",
        "predicted_explosive_v4",
        "delta_abs_parity",
        "local_extremal_condition_v4",
        "topology_specific_filter_v4",
        "probe_edge_graph_distance_before",
        "min_cut_probe_graph_distance_before",
        "largest_component_size",
        "after_component_sizes_recomputed",
    ]

    print("====================================")
    print("PHASE7 PREDICTION V4")
    print("====================================")
    print(f"Input  : {INPUT_CSV}")
    print(f"Output : {OUTPUT_CSV}")
    print(f"Summary: {OUTPUT_SUMMARY}")

    print("\n--- Metrics ---")
    print(summary.to_string(index=False))

    print("\n--- Predicted explosive samples ---")
    print(df[df["predicted_explosive_v4"] == True][show_cols].to_string(index=False))

    print("\n--- Missed explosive samples ---")
    print(df[
        (df["actual_explosive"] == True)
        & (df["predicted_explosive_v4"] == False)
    ][show_cols].to_string(index=False))

    print("\n--- False positive samples ---")
    print(df[
        (df["actual_explosive"] == False)
        & (df["predicted_explosive_v4"] == True)
    ][show_cols].to_string(index=False))


if __name__ == "__main__":
    main()