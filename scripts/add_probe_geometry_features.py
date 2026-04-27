import re
from pathlib import Path

import pandas as pd


PHASE7_DIR = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = PHASE7_DIR / "results" / "phase7_explosive_rule_refined.csv"
OUTPUT_CSV = PHASE7_DIR / "results" / "phase7_with_probe_geometry_features.csv"


def extract_edge_ids(text):
    return re.findall(r"e\d+", str(text))


def parse_probe_edges(sample_id):
    text = str(sample_id)

    # Standard form:
    # s0_cut_e7_probe_e0_e4
    # s0_probe_e2_e4
    match = re.search(r"probe_(.*)$", text)
    if match:
        return extract_edge_ids(match.group(1))

    # Full-cycle form:
    # s0_opposite_e0_e4
    # s1_adjacent_e0_e1
    # s2_near_e0_e2
    # s3_quarter_e0_e3
    return extract_edge_ids(text)


def parse_cut_edges(sample_id):
    text = str(sample_id)

    match = re.search(r"cut_(.*?)_probe", text)
    if not match:
        return []

    return extract_edge_ids(match.group(1))


def edge_id_to_index(edge_id):
    return int(str(edge_id).replace("e", ""))


def circular_distance(a, b, n=8):
    d = abs(a - b)
    return min(d, n - d)


def linear_distance(a, b):
    return abs(a - b)


def topology_is_ring(topology_id):
    return "ring8" in str(topology_id)


def distance_for_topology(a, b, topology_id):
    if topology_is_ring(topology_id):
        return circular_distance(a, b, n=8)
    return linear_distance(a, b)


def safe_min(values):
    return min(values) if values else None


def safe_max(values):
    return max(values) if values else None


def safe_mean(values):
    return sum(values) / len(values) if values else None


def compute_geometry(row):
    topology_id = row["topology_id"]
    sample_id = row["sample_id"]

    probe_edges = parse_probe_edges(sample_id)
    cut_edges = parse_cut_edges(sample_id)

    probe_idx = [edge_id_to_index(e) for e in probe_edges]
    cut_idx = [edge_id_to_index(e) for e in cut_edges]

    if len(probe_idx) >= 2:
        probe_pair_distance = distance_for_topology(
            probe_idx[0],
            probe_idx[1],
            topology_id,
        )
        probe_index_span = abs(probe_idx[0] - probe_idx[1])
    else:
        probe_pair_distance = None
        probe_index_span = None

    cut_probe_distances = []
    for c in cut_idx:
        for p in probe_idx:
            cut_probe_distances.append(distance_for_topology(c, p, topology_id))

    min_cut_probe_distance = safe_min(cut_probe_distances)
    max_cut_probe_distance = safe_max(cut_probe_distances)
    mean_cut_probe_distance = safe_mean(cut_probe_distances)

    is_probe_opposite_ring = (
        topology_is_ring(topology_id)
        and probe_pair_distance == 4
    )

    is_probe_adjacent = probe_pair_distance == 1
    is_probe_near = probe_pair_distance == 2
    is_probe_midrange = probe_pair_distance in [2, 3]

    return pd.Series({
        "probe_edges": ",".join(probe_edges),
        "cut_edges": ",".join(cut_edges),
        "probe_edge_count": len(probe_edges),
        "cut_edge_count": len(cut_edges),
        "probe_pair_distance": probe_pair_distance,
        "probe_index_span": probe_index_span,
        "min_cut_probe_distance": min_cut_probe_distance,
        "max_cut_probe_distance": max_cut_probe_distance,
        "mean_cut_probe_distance": mean_cut_probe_distance,
        "is_probe_opposite_ring": is_probe_opposite_ring,
        "is_probe_adjacent": is_probe_adjacent,
        "is_probe_near": is_probe_near,
        "is_probe_midrange": is_probe_midrange,
    })


def main():
    df = pd.read_csv(INPUT_CSV)

    geom_df = df.apply(compute_geometry, axis=1)
    out_df = pd.concat([df, geom_df], axis=1)

    out_df.to_csv(OUTPUT_CSV, index=False)

    print("====================================")
    print("PHASE7 PROBE GEOMETRY FEATURES")
    print("====================================")
    print(f"Input : {INPUT_CSV}")
    print(f"Output: {OUTPUT_CSV}")
    print(f"Rows  : {len(out_df)}")

    show_cols = [
        "topology_id",
        "sample_id",
        "is_explosive",
        "delta_abs_parity",
        "probe_edges",
        "cut_edges",
        "probe_pair_distance",
        "probe_index_span",
        "min_cut_probe_distance",
        "mean_cut_probe_distance",
        "largest_component_size",
        "component_balance_score",
        "after_spectral_entropy",
    ]

    print("\n--- Geometry preview ---")
    print(out_df[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()