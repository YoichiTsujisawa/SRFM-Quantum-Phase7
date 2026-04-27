import ast
import re
from pathlib import Path

import pandas as pd
import networkx as nx


INPUT_CSV = Path(r"E:\SRFM_QUANTUM_PHASE6\data\tables\phase6_b2_configuration_features.csv")

N_QUBITS = 8


RING8_EDGES = {
    f"e{i}": (i, (i + 1) % 8)
    for i in range(8)
}

CHAIN8_EDGES = {
    f"e{i}": (i, i + 1)
    for i in range(7)
}


def parse_dropped_edges(value):
    if pd.isna(value):
        return []

    return [tuple(e) for e in ast.literal_eval(str(value))]


def parse_cut_edges(sample_id):
    match = re.search(r"cut_(.*?)_probe", str(sample_id))
    if not match:
        return []

    return [
        part for part in match.group(1).split("_")
        if part.startswith("e")
    ]


def get_base_edges(topology_id):
    if "ring8" in str(topology_id):
        return RING8_EDGES
    elif "chain8" in str(topology_id):
        return CHAIN8_EDGES
    else:
        raise ValueError(f"Unknown topology: {topology_id}")


def same_edge(a, b):
    return tuple(a) == tuple(b) or tuple(a) == tuple(reversed(b))


def build_graph(row):
    base_edges = get_base_edges(row["topology_id"])

    cut_edges = set(parse_cut_edges(row["sample_id"]))
    before_edges = [
        edge for eid, edge in base_edges.items()
        if eid not in cut_edges
    ]

    dropped = parse_dropped_edges(row["dropped_edge_qubits"])

    after_edges = [
        edge for edge in before_edges
        if not any(same_edge(edge, d) for d in dropped)
    ]

    G = nx.Graph()
    G.add_nodes_from(range(N_QUBITS))
    G.add_edges_from(after_edges)

    return G


def get_component_sizes(G):
    comps = list(nx.connected_components(G))
    sizes = sorted([len(c) for c in comps], reverse=True)
    return sizes


def parse_component_sizes(value):
    if pd.isna(value):
        return []

    return sorted(ast.literal_eval(str(value)), reverse=True)


def main():
    df = pd.read_csv(INPUT_CSV)

    total = len(df)
    match_count = 0

    mismatch_samples = []

    for _, row in df.iterrows():
        G = build_graph(row)

        computed_sizes = get_component_sizes(G)
        expected_sizes = parse_component_sizes(row["component_sizes"])

        if computed_sizes == expected_sizes:
            match_count += 1
        else:
            mismatch_samples.append({
                "topology_id": row["topology_id"],
                "sample_id": row["sample_id"],
                "expected": expected_sizes,
                "computed": computed_sizes
            })

    print("====================================")
    print("GRAPH RECONSTRUCTION VALIDATION")
    print("====================================")
    print(f"Total samples   : {total}")
    print(f"Matched samples : {match_count}")
    print(f"Accuracy        : {match_count / total:.4f}")

    if mismatch_samples:
        print("\n--- MISMATCH EXAMPLES ---")
        for m in mismatch_samples[:5]:
            print(m)
    else:
        print("\nAll samples matched perfectly.")


if __name__ == "__main__":
    main()