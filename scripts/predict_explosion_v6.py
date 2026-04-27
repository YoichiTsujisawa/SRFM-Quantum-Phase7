from pathlib import Path

import pandas as pd


ROOT = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = ROOT / "results" / "phase7_directional_profile_gradient.csv"

OUTPUT_CSV = ROOT / "results" / "phase7_prediction_v6.csv"
OUTPUT_SUMMARY = ROOT / "results" / "phase7_prediction_v6_summary.csv"


def to_bool_series(series):
    if series.dtype == object:
        return series.astype(str).str.lower().map({
            "true": True,
            "false": False,
        })
    return series


def v5_condition(row):
    return bool(row["predicted_explosive_v5"])


def gradient_sign_mixture_condition(row):
    """
    v6追加条件:
    cut → probe の profile gradient に正負混在がある場合のみ発火候補。

    chain8_endpoint は cut が存在しないため、
    v5で拾えていれば gradient condition は True とする。
    """
    if pd.isna(row["positive_gradient_count"]) or pd.isna(row["negative_gradient_count"]):
        return True

    return (
        row["positive_gradient_count"] >= 1
        and row["negative_gradient_count"] >= 1
    )


def predict_v6(row):
    return v5_condition(row) and gradient_sign_mixture_condition(row)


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

    df["gradient_sign_mixture_condition_v6"] = df.apply(
        gradient_sign_mixture_condition,
        axis=1,
    )

    df["predicted_explosive_v6"] = df.apply(
        predict_v6,
        axis=1,
    )

    summary = pd.DataFrame([{
        "model": "prediction_v6",
        "description": "v5 rule AND mixed-sign cut-to-probe profile gradient",
        **metrics(df, "predicted_explosive_v6"),
    }])

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_CSV, index=False)
    summary.to_csv(OUTPUT_SUMMARY, index=False)

    show_cols = [
        "topology_id",
        "validation_sample_id",
        "actual_explosive",
        "predicted_explosive_v5",
        "predicted_explosive_v6",
        "delta_abs_parity",
        "gradient_sign_mixture_condition_v6",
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
    print("PHASE7 PREDICTION V6")
    print("====================================")
    print(f"Input  : {INPUT_CSV}")
    print(f"Output : {OUTPUT_CSV}")
    print(f"Summary: {OUTPUT_SUMMARY}")

    print("\n--- Metrics ---")
    print(summary.to_string(index=False))

    print("\n--- Predicted explosive samples ---")
    print(df[df["predicted_explosive_v6"] == True][show_cols].to_string(index=False))

    print("\n--- Missed explosive samples ---")
    print(df[
        (df["actual_explosive"] == True)
        & (df["predicted_explosive_v6"] == False)
    ][show_cols].to_string(index=False))

    print("\n--- False positive samples ---")
    print(df[
        (df["actual_explosive"] == False)
        & (df["predicted_explosive_v6"] == True)
    ][show_cols].to_string(index=False))


if __name__ == "__main__":
    main()