from pathlib import Path
import ast

import pandas as pd


ROOT = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = ROOT / "results" / "phase7_prediction_v4.csv"
OUTPUT_CSV = ROOT / "results" / "phase7_fp_vs_tp_profile_alignment.csv"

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


def edge_tuple(edge_id, topology_id):
    if topology_id == "chain8_endpoint":
        return CHAIN8_EDGES[edge_id]
    return RING8_EDGES[edge_id]


def edge_weight_stats(edge_ids, topology_id):
    nodes = []

    for eid in edge_ids:
        a, b = edge_tuple(eid, topology_id)
        nodes.extend([a, b])

    weights = [PROFILE_WEIGHTS_8[n] for n in nodes]

    if not weights:
        return {
            "node_list": "",
            "profile_weight_min": None,
            "profile_weight_max": None,
            "profile_weight_mean": None,
            "profile_weight_sum": None,
            "profile_weight_span": None,
        }

    return {
        "node_list": ",".join(str(n) for n in nodes),
        "profile_weight_min": min(weights),
        "profile_weight_max": max(weights),
        "profile_weight_mean": sum(weights) / len(weights),
        "profile_weight_sum": sum(weights),
        "profile_weight_span": max(weights) - min(weights),
    }


def classify_result(row):
    pred = bool(row["predicted_explosive_v4"])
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

    if df["predicted_explosive_v4"].dtype == object:
        df["predicted_explosive_v4"] = df["predicted_explosive_v4"].astype(str).str.lower().map({
            "true": True,
            "false": False,
        })

    rows = []

    for _, row in df.iterrows():
        topology_id = row["topology_id"]

        probe_edges = parse_edges(row["probe_edges"])
        cut_edges = parse_edges(row["cut_edges"])

        probe_stats = edge_weight_stats(probe_edges, topology_id)
        cut_stats = edge_weight_stats(cut_edges, topology_id)

        out = row.to_dict()
        out["result_type_v4"] = classify_result(row)

        for k, v in probe_stats.items():
            out[f"probe_{k}"] = v

        for k, v in cut_stats.items():
            out[f"cut_{k}"] = v

        out["probe_cut_weight_mean_gap"] = (
            out["probe_profile_weight_mean"] - out["cut_profile_weight_mean"]
            if out["cut_profile_weight_mean"] is not None
            else None
        )

        out["probe_cut_weight_sum_gap"] = (
            out["probe_profile_weight_sum"] - out["cut_profile_weight_sum"]
            if out["cut_profile_weight_sum"] is not None
            else None
        )

        rows.append(out)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_CSV, index=False)

    print("====================================")
    print("PHASE7 FP vs TP PROFILE ALIGNMENT")
    print("====================================")
    print(f"Input : {INPUT_CSV}")
    print(f"Output: {OUTPUT_CSV}")
    print(f"Rows  : {len(out_df)}")

    show_cols = [
        "result_type_v4",
        "topology_id",
        "validation_sample_id",
        "actual_explosive",
        "predicted_explosive_v4",
        "delta_abs_parity",
        "cut_edges",
        "probe_edges",
        "probe_node_list",
        "probe_profile_weight_mean",
        "probe_profile_weight_sum",
        "probe_profile_weight_span",
        "cut_node_list",
        "cut_profile_weight_mean",
        "cut_profile_weight_sum",
        "probe_cut_weight_mean_gap",
        "probe_cut_weight_sum_gap",
        "probe_edge_graph_distance_before",
        "min_cut_probe_graph_distance_before",
        "after_component_sizes_recomputed",
    ]

    print("\n--- TP / FP focus ---")
    focus = out_df[out_df["result_type_v4"].isin(["TP", "FP"])]
    print(focus[show_cols].to_string(index=False))

    print("\n--- Group summary by result type ---")
    summary_cols = [
        "probe_profile_weight_mean",
        "probe_profile_weight_sum",
        "probe_profile_weight_span",
        "cut_profile_weight_mean",
        "cut_profile_weight_sum",
        "probe_cut_weight_mean_gap",
        "probe_cut_weight_sum_gap",
        "delta_abs_parity",
    ]

    print(
        out_df.groupby("result_type_v4")[summary_cols]
        .mean(numeric_only=True)
        .reset_index()
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()