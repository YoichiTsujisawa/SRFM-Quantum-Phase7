from pathlib import Path

import pandas as pd


ROOT = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = ROOT / "results" / "phase7_fp_vs_tp_profile_alignment.csv"

OUTPUT_CSV = ROOT / "results" / "phase7_prediction_v5.csv"
OUTPUT_SUMMARY = ROOT / "results" / "phase7_prediction_v5_summary.csv"


def to_bool_series(series):
    if series.dtype == object:
        return series.astype(str).str.lower().map({
            "true": True,
            "false": False,
        })
    return series


def v4_condition(row):
    return bool(row["predicted_explosive_v4"])


def energy_alignment_condition(row):
    """
    v5追加条件:
    probe側のprofile weight平均がcut側より強い場合に発火候補。

    chain8_endpoint は cut が存在しないため、
    v4で拾えていれば energy condition は True とする。
    """
    if pd.isna(row["cut_profile_weight_mean"]):
        return True

    return row["probe_cut_weight_mean_gap"] > 0


def predict_v5(row):
    return v4_condition(row) and energy_alignment_condition(row)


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
    df["predicted_explosive_v4"] = to_bool_series(df["predicted_explosive_v4"])

    df["energy_alignment_condition_v5"] = df.apply(
        energy_alignment_condition,
        axis=1,
    )

    df["predicted_explosive_v5"] = df.apply(
        predict_v5,
        axis=1,
    )

    summary = pd.DataFrame([{
        "model": "prediction_v5",
        "description": "v4 local geometry rule AND probe_cut_weight_mean_gap > 0",
        **metrics(df, "predicted_explosive_v5"),
    }])

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_CSV, index=False)
    summary.to_csv(OUTPUT_SUMMARY, index=False)

    show_cols = [
        "topology_id",
        "validation_sample_id",
        "actual_explosive",
        "predicted_explosive_v4",
        "predicted_explosive_v5",
        "delta_abs_parity",
        "energy_alignment_condition_v5",
        "probe_profile_weight_mean",
        "cut_profile_weight_mean",
        "probe_cut_weight_mean_gap",
        "probe_profile_weight_sum",
        "cut_profile_weight_sum",
        "probe_cut_weight_sum_gap",
        "probe_edge_graph_distance_before",
        "min_cut_probe_graph_distance_before",
        "after_component_sizes_recomputed",
    ]

    print("====================================")
    print("PHASE7 PREDICTION V5")
    print("====================================")
    print(f"Input  : {INPUT_CSV}")
    print(f"Output : {OUTPUT_CSV}")
    print(f"Summary: {OUTPUT_SUMMARY}")

    print("\n--- Metrics ---")
    print(summary.to_string(index=False))

    print("\n--- Predicted explosive samples ---")
    print(df[df["predicted_explosive_v5"] == True][show_cols].to_string(index=False))

    print("\n--- Missed explosive samples ---")
    print(df[
        (df["actual_explosive"] == True)
        & (df["predicted_explosive_v5"] == False)
    ][show_cols].to_string(index=False))

    print("\n--- False positive samples ---")
    print(df[
        (df["actual_explosive"] == False)
        & (df["predicted_explosive_v5"] == True)
    ][show_cols].to_string(index=False))


if __name__ == "__main__":
    main()