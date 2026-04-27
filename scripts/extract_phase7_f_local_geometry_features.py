from __future__ import annotations

import ast
import json
from pathlib import Path

import networkx as nx
import pandas as pd


ROOT = Path(r"E:\SRFM_quantum_phase7")

INPUT_RESULTS = ROOT / "results" / "phase7_e_validation_results.csv"
INPUT_SPECS = ROOT / "results" / "phase7_e_validation_specs.json"

OUTPUT_CSV = ROOT / "results" / "phase7_f_local_geometry_features.csv"


N_QUBITS = 8

RING8_EDGES = {
    f"e{i}": (i, (i + 1) % 8)
    for i in range(8)
}

CHAIN8_EDGES = {
    f"e{i}": (i, i + 1)
    for i in range(7)
}


def edge_id_to_tuple(edge_id, topology_id):
    if topology_id == "chain8_endpoint":
        return CHAIN8_EDGES[edge_id]
    return RING8_EDGES[edge_id]


def build_before_graph(topology_id, cut_edges):
    if topology_id == "chain8_endpoint":
        edge_dict = CHAIN8_EDGES
    else:
        edge_dict = RING8_EDGES

    G = nx.Graph()
    G.add_nodes_from(range(N_QUBITS))

    for eid, edge in edge_dict.items():
        if eid not in set(cut_edges):
            G.add_edge(*edge, edge_id=eid)

    return G


def build_after_graph(topology_id, cut_edges, probe_edges):
    if topology_id == "chain8_endpoint":
        edge_dict = CHAIN8_EDGES
    else:
        edge_dict = RING8_EDGES

    removed = set(cut_edges) | set(probe_edges)

    G = nx.Graph()
    G.add_nodes_from(range(N_QUBITS))

    for eid, edge in edge_dict.items():
        if eid not in removed:
            G.add_edge(*edge, edge_id=eid)

    return G


def component_id_map(G):
    mapping = {}
    components = list(nx.connected_components(G))

    for idx, comp in enumerate(components):
        for node in comp:
            mapping[node] = idx

    return mapping, components


def node_component_size(node, comp_map, components):
    cid = comp_map[node]
    return len(components[cid])


def edge_endpoint_component_ids(edge, comp_map):
    a, b = edge
    return comp_map[a], comp_map[b]


def shortest_distance_safe(G, a, b):
    try:
        return nx.shortest_path_length(G, a, b)
    except nx.NetworkXNoPath:
        return None


def min_distance_between_sets(G, set_a, set_b):
    vals = []

    for a in set_a:
        for b in set_b:
            d = shortest_distance_safe(G, a, b)
            if d is not None:
                vals.append(d)

    return min(vals) if vals else None


def edge_boundary_score(edge, comp_map):
    a, b = edge
    return int(comp_map[a] != comp_map[b])


def parse_component_sizes(value):
    if pd.isna(value):
        return []
    if isinstance(value, list):
        return value
    return ast.literal_eval(str(value))


def compute_local_features(spec, result_row):
    topology_id = spec["topology_id"]
    cut_edges = spec["cut_edges"]
    probe_edges = spec["probe_edges"]

    G_before = build_before_graph(topology_id, cut_edges)
    G_after = build_after_graph(topology_id, cut_edges, probe_edges)

    before_map, before_components = component_id_map(G_before)
    after_map, after_components = component_id_map(G_after)

    probe_edge_tuples = [
        edge_id_to_tuple(eid, topology_id)
        for eid in probe_edges
    ]

    cut_edge_tuples = [
        edge_id_to_tuple(eid, topology_id)
        for eid in cut_edges
    ]

    # Probe endpoint component structure before removal
    probe_endpoint_nodes = sorted(set(
        node for edge in probe_edge_tuples for node in edge
    ))

    probe_before_component_ids = [
        edge_endpoint_component_ids(edge, before_map)
        for edge in probe_edge_tuples
    ]

    probe_edges_cross_component_before = [
        int(a != b) for a, b in probe_before_component_ids
    ]

    probe_same_component_before = int(
        len(set(before_map[n] for n in probe_endpoint_nodes)) == 1
    )

    probe_endpoint_component_sizes_before = [
        node_component_size(n, before_map, before_components)
        for n in probe_endpoint_nodes
    ]

    # After removal: how many components contain probe endpoints?
    probe_after_component_ids = [
        after_map[n] for n in probe_endpoint_nodes
    ]

    n_probe_endpoint_components_after = len(set(probe_after_component_ids))

    probe_endpoint_component_sizes_after = [
        node_component_size(n, after_map, after_components)
        for n in probe_endpoint_nodes
    ]

    # Distance between the two probe edges in before graph
    if len(probe_edge_tuples) == 2:
        e1_nodes = set(probe_edge_tuples[0])
        e2_nodes = set(probe_edge_tuples[1])
        probe_edge_graph_distance_before = min_distance_between_sets(
            G_before,
            e1_nodes,
            e2_nodes,
        )
    else:
        probe_edge_graph_distance_before = None

    # cut-probe graph distance before probe removal
    if cut_edge_tuples:
        cut_nodes = set(node for edge in cut_edge_tuples for node in edge)
        probe_nodes = set(probe_endpoint_nodes)
        min_cut_probe_graph_distance_before = min_distance_between_sets(
            G_before,
            cut_nodes,
            probe_nodes,
        )
    else:
        min_cut_probe_graph_distance_before = None

    # Whether probe edges are bridges in before graph
    bridges_before = set(tuple(sorted(e)) for e in nx.bridges(G_before))
    probe_is_bridge_before = [
        int(tuple(sorted(edge)) in bridges_before)
        for edge in probe_edge_tuples
    ]

    # Degree features
    before_degrees = dict(G_before.degree())
    probe_endpoint_degrees_before = [
        before_degrees[n] for n in probe_endpoint_nodes
    ]

    # Component fragmentation by probe
    before_component_count = nx.number_connected_components(G_before)
    after_component_count = nx.number_connected_components(G_after)

    local = {
        "cut_edges": ",".join(cut_edges),
        "probe_edges": ",".join(probe_edges),

        "before_component_count": before_component_count,
        "after_component_count": after_component_count,
        "delta_component_count": after_component_count - before_component_count,

        "probe_same_component_before": probe_same_component_before,
        "probe_crosses_component_before_sum": sum(probe_edges_cross_component_before),

        "n_probe_endpoint_components_after": n_probe_endpoint_components_after,

        "probe_edge_graph_distance_before": probe_edge_graph_distance_before,
        "min_cut_probe_graph_distance_before": min_cut_probe_graph_distance_before,

        "probe_bridge_count_before": sum(probe_is_bridge_before),
        "probe_all_bridges_before": int(all(probe_is_bridge_before)),
        "probe_any_bridge_before": int(any(probe_is_bridge_before)),

        "probe_endpoint_degree_min_before": min(probe_endpoint_degrees_before),
        "probe_endpoint_degree_max_before": max(probe_endpoint_degrees_before),
        "probe_endpoint_degree_mean_before": (
            sum(probe_endpoint_degrees_before) / len(probe_endpoint_degrees_before)
        ),

        "probe_endpoint_component_size_min_before": min(probe_endpoint_component_sizes_before),
        "probe_endpoint_component_size_max_before": max(probe_endpoint_component_sizes_before),
        "probe_endpoint_component_size_mean_before": (
            sum(probe_endpoint_component_sizes_before)
            / len(probe_endpoint_component_sizes_before)
        ),

        "probe_endpoint_component_size_min_after": min(probe_endpoint_component_sizes_after),
        "probe_endpoint_component_size_max_after": max(probe_endpoint_component_sizes_after),
        "probe_endpoint_component_size_mean_after": (
            sum(probe_endpoint_component_sizes_after)
            / len(probe_endpoint_component_sizes_after)
        ),

        "after_component_sizes_recomputed": json.dumps(
            sorted([len(c) for c in after_components], reverse=True)
        ),
    }

    return local


def main():
    results = pd.read_csv(INPUT_RESULTS)

    with INPUT_SPECS.open("r", encoding="utf-8") as f:
        specs = json.load(f)

    spec_map = {
        (s["topology_id"], s["validation_sample_id"]): s
        for s in specs
    }

    rows = []

    for _, r in results.iterrows():
        key = (r["topology_id"], r["validation_sample_id"])
        spec = spec_map[key]

        local = compute_local_features(spec, r)

        row = r.to_dict()
        row.update(local)
        rows.append(row)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_CSV, index=False)

    print("====================================")
    print("PHASE7-F LOCAL GEOMETRY FEATURES")
    print("====================================")
    print(f"Input results: {INPUT_RESULTS}")
    print(f"Input specs  : {INPUT_SPECS}")
    print(f"Output       : {OUTPUT_CSV}")
    print(f"Rows         : {len(out_df)}")

    show_cols = [
        "topology_id",
        "validation_sample_id",
        "predicted_explosive",
        "actual_explosive",
        "delta_abs_parity",
        "cut_edges",
        "probe_edges",
        "probe_edge_graph_distance_before",
        "min_cut_probe_graph_distance_before",
        "probe_bridge_count_before",
        "probe_endpoint_degree_mean_before",
        "n_probe_endpoint_components_after",
        "after_component_sizes_recomputed",
    ]

    print("\n--- Local geometry preview ---")
    print(out_df[show_cols].to_string(index=False))

    print("\n--- Explosive actual samples ---")
    print(out_df[out_df["actual_explosive"] == True][show_cols].to_string(index=False))


if __name__ == "__main__":
    main()