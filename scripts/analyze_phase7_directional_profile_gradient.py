from pathlib import Path

import pandas as pd


ROOT = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = ROOT / "results" / "phase7_prediction_v5.csv"
OUTPUT_CSV = ROOT / "results" / "phase7_directional_profile_gradient.csv"

PROFILE_WEIGHTS_8 = [1.00, 0.85, 0.70, 0.60, 0.60, 0.70, 0.85, 1.00]

RING8_EDGES = {
    f"e{i}": (i, (i + 1) % 8)
    for i in range(8)
}

CHAIN8_EDGES = {
    f"e{i}": (i, i + 1)
    for i in range(7)
}


def parse_edges(value):
    if pd.isna(value) or str(value).strip() == "":
        return []
    return [x.strip() for x in str(value).split(",") if x.strip()]


def edge_nodes(edge_id, topology_id):
    if topology_id == "chain8_endpoint":
        return CHAIN8_EDGES[edge_id]
    return RING8_EDGES[edge_id]


def edge_center(edge_id, topology_id):
    a, b = edge_nodes(edge_id, topology_id)
    return (a + b) / 2.0


def edge_weight_mean(edge_id, topology_id):
    a, b = edge_nodes(edge_id, topology_id)
    return (PROFILE_WEIGHTS_8[a] + PROFILE_WEIGHTS_8[b]) / 2.0


def circular_signed_distance(a, b, n=8):
    """
    signed distance from a to b on ring, shortest direction.
    Positive means forward index direction.
    """
    raw = (b - a) % n
    if raw > n / 2:
        return raw - n
    return raw


def linear_signed_distance(a, b):
    return b - a


def signed_distance(a, b, topology_id):
    if "ring8" in topology_id:
        return circular_signed_distance(a, b, n=8)
    return linear_signed_distance(a, b)


def compute_directional_features(row):
    topology_id = row["topology_id"]

    cut_edges = parse_edges(row["cut_edges"])
    probe_edges = parse_edges(row["probe_edges"])

    probe_weight_means = [
        edge_weight_mean(e, topology_id)
        for e in probe_edges
    ]

    cut_weight_means = [
        edge_weight_mean(e, topology_id)
        for e in cut_edges
    ]

    probe_centers = [
        edge_center(e, topology_id)
        for e in probe_edges
    ]

    cut_centers = [
        edge_center(e, topology_id)
        for e in cut_edges
    ]

    if probe_weight_means:
        probe_weight_min = min(probe_weight_means)
        probe_weight_max = max(probe_weight_means)
        probe_weight_mean = sum(probe_weight_means) / len(probe_weight_means)
        probe_weight_asymmetry = abs(probe_weight_means[0] - probe_weight_means[-1])
    else:
        probe_weight_min = None
        probe_weight_max = None
        probe_weight_mean = None
        probe_weight_asymmetry = None

    if cut_weight_means:
        cut_weight_mean = sum(cut_weight_means) / len(cut_weight_means)
        cut_weight_min = min(cut_weight_means)
        cut_weight_max = max(cut_weight_means)
    else:
        cut_weight_mean = None
        cut_weight_min = None
        cut_weight_max = None

    # Direction from cut center to probe center
    cut_to_probe_signed_distances = []
    cut_to_probe_weight_gradients = []

    for c_edge, c_center in zip(cut_edges, cut_centers):
        cw = edge_weight_mean(c_edge, topology_id)

        for p_edge, p_center in zip(probe_edges, probe_centers):
            pw = edge_weight_mean(p_edge, topology_id)

            d = signed_distance(c_center, p_center, topology_id)
            grad = pw - cw

            cut_to_probe_signed_distances.append(d)
            cut_to_probe_weight_gradients.append(grad)

    if cut_to_probe_weight_gradients:
        max_cut_to_probe_gradient = max(cut_to_probe_weight_gradients)
        min_cut_to_probe_gradient = min(cut_to_probe_weight_gradients)
        mean_cut_to_probe_gradient = (
            sum(cut_to_probe_weight_gradients)
            / len(cut_to_probe_weight_gradients)
        )
        positive_gradient_count = sum(
            1 for g in cut_to_probe_weight_gradients if g > 0
        )
        negative_gradient_count = sum(
            1 for g in cut_to_probe_weight_gradients if g < 0
        )
    else:
        max_cut_to_probe_gradient = None
        min_cut_to_probe_gradient = None
        mean_cut_to_probe_gradient = None
        positive_gradient_count = None
        negative_gradient_count = None

    return pd.Series({
        "probe_edge_weight_means": ",".join(f"{x:.3f}" for x in probe_weight_means),
        "cut_edge_weight_means": ",".join(f"{x:.3f}" for x in cut_weight_means),

        "probe_edge_centers": ",".join(f"{x:.1f}" for x in probe_centers),
        "cut_edge_centers": ",".join(f"{x:.1f}" for x in cut_centers),

        "probe_edge_weight_min": probe_weight_min,
        "probe_edge_weight_max": probe_weight_max,
        "probe_edge_weight_mean": probe_weight_mean,
        "probe_edge_weight_asymmetry": probe_weight_asymmetry,

        "cut_edge_weight_mean": cut_weight_mean,
        "cut_edge_weight_min": cut_weight_min,
        "cut_edge_weight_max": cut_weight_max,

        "cut_to_probe_signed_distances": ",".join(
            f"{x:.1f}" for x in cut_to_probe_signed_distances
        ),
        "cut_to_probe_weight_gradients": ",".join(
            f"{x:.3f}" for x in cut_to_probe_weight_gradients
        ),

        "max_cut_to_probe_gradient": max_cut_to_probe_gradient,
        "min_cut_to_probe_gradient": min_cut_to_probe_gradient,
        "mean_cut_to_probe_gradient": mean_cut_to_probe_gradient,
        "positive_gradient_count": positive_gradient_count,
        "negative_gradient_count": negative_gradient_count,
    })


def result_type(row):
    pred = bool(row["predicted_explosive_v5"])
    actual = bool(row["actual_explosive"])

    if pred and actual:
        return "TP"
    if pred and not actual:
        return "FP"
    if not pred and actual:
        return "FN"
    return "TN"


def main():
    df = pd.read_csv(INPUT_CSV)

    if df["actual_explosive"].dtype == object:
        df["actual_explosive"] = df["actual_explosive"].astype(str).str.lower().map({
            "true": True,
            "false": False,
        })

    if df["predicted_explosive_v5"].dtype == object:
        df["predicted_explosive_v5"] = df["predicted_explosive_v5"].astype(str).str.lower().map({
            "true": True,
            "false": False,
        })

    directional_df = df.apply(compute_directional_features, axis=1)
    out_df = pd.concat([df, directional_df], axis=1)

    out_df["result_type_v5"] = out_df.apply(result_type, axis=1)

    out_df.to_csv(OUTPUT_CSV, index=False)

    print("====================================")
    print("PHASE7 DIRECTIONAL PROFILE GRADIENT")
    print("====================================")
    print(f"Input : {INPUT_CSV}")
    print(f"Output: {OUTPUT_CSV}")
    print(f"Rows  : {len(out_df)}")

    show_cols = [
        "result_type_v5",
        "topology_id",
        "validation_sample_id",
        "actual_explosive",
        "predicted_explosive_v5",
        "delta_abs_parity",
        "cut_edges",
        "probe_edges",
        "probe_edge_weight_means",
        "cut_edge_weight_means",
        "probe_edge_centers",
        "cut_edge_centers",
        "cut_to_probe_signed_distances",
        "cut_to_probe_weight_gradients",
        "max_cut_to_probe_gradient",
        "min_cut_to_probe_gradient",
        "mean_cut_to_probe_gradient",
        "positive_gradient_count",
        "negative_gradient_count",
    ]

    print("\n--- TP / FP focus ---")
    focus = out_df[out_df["result_type_v5"].isin(["TP", "FP"])]
    print(focus[show_cols].to_string(index=False))

    print("\n--- Group summary ---")
    summary_cols = [
        "probe_edge_weight_mean",
        "probe_edge_weight_asymmetry",
        "cut_edge_weight_mean",
        "max_cut_to_probe_gradient",
        "min_cut_to_probe_gradient",
        "mean_cut_to_probe_gradient",
        "positive_gradient_count",
        "negative_gradient_count",
        "delta_abs_parity",
    ]

    print(
        out_df.groupby("result_type_v5")[summary_cols]
        .mean(numeric_only=True)
        .reset_index()
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()