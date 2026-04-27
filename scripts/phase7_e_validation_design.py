import itertools
import json
from pathlib import Path

import pandas as pd
import networkx as nx
import numpy as np


PHASE7_DIR = Path(r"E:\SRFM_quantum_phase7")

OUTPUT_CSV = PHASE7_DIR / "results" / "phase7_e_validation_design.csv"

N_QUBITS = 8

RING8_EDGES = {
    f"e{i}": (i, (i + 1) % 8)
    for i in range(8)
}

CHAIN8_EDGES = {
    f"e{i}": (i, i + 1)
    for i in range(7)
}


def circular_distance(a, b, n=8):
    d = abs(a - b)
    return min(d, n - d)


def linear_distance(a, b):
    return abs(a - b)


def edge_id_to_index(eid):
    return int(eid.replace("e", ""))


def build_graph(edge_dict, cut_edges, probe_edges):
    edges = [
        edge for eid, edge in edge_dict.items()
        if eid not in set(cut_edges)
        and eid not in set(probe_edges)
    ]

    G = nx.Graph()
    G.add_nodes_from(range(N_QUBITS))
    G.add_edges_from(edges)
    return G, edges


def laplacian_spectrum(G):
    L = nx.laplacian_matrix(G).toarray().astype(float)
    eigvals = np.linalg.eigvalsh(L)
    return np.sort(np.real(eigvals))


def spectral_entropy(eigvals, eps=1e-12):
    vals = np.array(eigvals, dtype=float)
    vals = vals[vals > eps]

    if len(vals) == 0:
        return 0.0

    p = vals / vals.sum()
    return float(-np.sum(p * np.log2(p + eps)))


def component_features(G):
    comps = list(nx.connected_components(G))
    sizes = sorted([len(c) for c in comps], reverse=True)

    largest = sizes[0] if sizes else 0
    balance = min(sizes) / max(sizes) if sizes and max(sizes) > 0 else 0.0

    return sizes, largest, balance, len(comps)


def spectral_component_basin(largest_component_size, delta_components, after_entropy):
    return (
        largest_component_size in [3, 4]
        and delta_components == 2
        and 1.85 <= after_entropy <= 2.20
    )


def topology_conditioned_probe_rule(topology_id, probe_pair_distance):
    if topology_id == "chain8_endpoint":
        return probe_pair_distance == 2

    if topology_id == "ring8_one_edge_removed":
        return probe_pair_distance == 4

    if topology_id == "ring8_two_edges_removed":
        return probe_pair_distance == 3

    return False


def classify_case(predicted):
    if predicted:
        return "explosive_expected"
    return "non_explosive_expected"


def generate_ring_one_cut_cases():
    rows = []
    topology_id = "ring8_one_edge_removed"

    edge_ids = list(RING8_EDGES.keys())

    for cut in edge_ids:
        remaining = [e for e in edge_ids if e != cut]

        for probe_pair in itertools.combinations(remaining, 2):
            cut_edges = [cut]
            probe_edges = list(probe_pair)

            before_G, before_edges = build_graph(RING8_EDGES, cut_edges, [])
            after_G, after_edges = build_graph(RING8_EDGES, cut_edges, probe_edges)

            before_components = nx.number_connected_components(before_G)
            after_components = nx.number_connected_components(after_G)
            delta_components = after_components - before_components

            sizes, largest, balance, n_components = component_features(after_G)

            eig_after = laplacian_spectrum(after_G)
            after_entropy = spectral_entropy(eig_after)

            p0, p1 = [edge_id_to_index(e) for e in probe_edges]
            d = circular_distance(p0, p1)

            basin = spectral_component_basin(largest, delta_components, after_entropy)
            geom = topology_conditioned_probe_rule(topology_id, d)
            predicted = basin and geom

            rows.append({
                "topology_id": topology_id,
                "validation_sample_id": f"val_cut_{cut}_probe_{probe_edges[0]}_{probe_edges[1]}",
                "cut_edges": ",".join(cut_edges),
                "probe_edges": ",".join(probe_edges),
                "probe_pair_distance": d,
                "before_component_count": before_components,
                "after_component_count": after_components,
                "delta_zero_eigenvalue_multiplicity": delta_components,
                "component_sizes": json.dumps(sizes),
                "largest_component_size": largest,
                "component_balance_score": balance,
                "after_spectral_entropy": after_entropy,
                "spectral_component_basin": basin,
                "topology_conditioned_probe_match": geom,
                "predicted_explosive_v3_fixed": predicted,
                "validation_category": classify_case(predicted),
                "before_edges_json": json.dumps(before_edges),
                "after_edges_json": json.dumps(after_edges),
            })

    return rows


def generate_ring_two_cut_cases():
    rows = []
    topology_id = "ring8_two_edges_removed"

    edge_ids = list(RING8_EDGES.keys())

    for cut_pair in itertools.combinations(edge_ids, 2):
        remaining = [e for e in edge_ids if e not in cut_pair]

        for probe_pair in itertools.combinations(remaining, 2):
            cut_edges = list(cut_pair)
            probe_edges = list(probe_pair)

            before_G, before_edges = build_graph(RING8_EDGES, cut_edges, [])
            after_G, after_edges = build_graph(RING8_EDGES, cut_edges, probe_edges)

            before_components = nx.number_connected_components(before_G)
            after_components = nx.number_connected_components(after_G)
            delta_components = after_components - before_components

            sizes, largest, balance, n_components = component_features(after_G)

            eig_after = laplacian_spectrum(after_G)
            after_entropy = spectral_entropy(eig_after)

            p0, p1 = [edge_id_to_index(e) for e in probe_edges]
            d = circular_distance(p0, p1)

            basin = spectral_component_basin(largest, delta_components, after_entropy)
            geom = topology_conditioned_probe_rule(topology_id, d)
            predicted = basin and geom

            rows.append({
                "topology_id": topology_id,
                "validation_sample_id": (
                    f"val_cut_{cut_edges[0]}_{cut_edges[1]}"
                    f"_probe_{probe_edges[0]}_{probe_edges[1]}"
                ),
                "cut_edges": ",".join(cut_edges),
                "probe_edges": ",".join(probe_edges),
                "probe_pair_distance": d,
                "before_component_count": before_components,
                "after_component_count": after_components,
                "delta_zero_eigenvalue_multiplicity": delta_components,
                "component_sizes": json.dumps(sizes),
                "largest_component_size": largest,
                "component_balance_score": balance,
                "after_spectral_entropy": after_entropy,
                "spectral_component_basin": basin,
                "topology_conditioned_probe_match": geom,
                "predicted_explosive_v3_fixed": predicted,
                "validation_category": classify_case(predicted),
                "before_edges_json": json.dumps(before_edges),
                "after_edges_json": json.dumps(after_edges),
            })

    return rows


def generate_chain_cases():
    rows = []
    topology_id = "chain8_endpoint"

    edge_ids = list(CHAIN8_EDGES.keys())

    for probe_pair in itertools.combinations(edge_ids, 2):
        cut_edges = []
        probe_edges = list(probe_pair)

        before_G, before_edges = build_graph(CHAIN8_EDGES, cut_edges, [])
        after_G, after_edges = build_graph(CHAIN8_EDGES, cut_edges, probe_edges)

        before_components = nx.number_connected_components(before_G)
        after_components = nx.number_connected_components(after_G)
        delta_components = after_components - before_components

        sizes, largest, balance, n_components = component_features(after_G)

        eig_after = laplacian_spectrum(after_G)
        after_entropy = spectral_entropy(eig_after)

        p0, p1 = [edge_id_to_index(e) for e in probe_edges]
        d = linear_distance(p0, p1)

        basin = spectral_component_basin(largest, delta_components, after_entropy)
        geom = topology_conditioned_probe_rule(topology_id, d)
        predicted = basin and geom

        rows.append({
            "topology_id": topology_id,
            "validation_sample_id": f"val_probe_{probe_edges[0]}_{probe_edges[1]}",
            "cut_edges": "",
            "probe_edges": ",".join(probe_edges),
            "probe_pair_distance": d,
            "before_component_count": before_components,
            "after_component_count": after_components,
            "delta_zero_eigenvalue_multiplicity": delta_components,
            "component_sizes": json.dumps(sizes),
            "largest_component_size": largest,
            "component_balance_score": balance,
            "after_spectral_entropy": after_entropy,
            "spectral_component_basin": basin,
            "topology_conditioned_probe_match": geom,
            "predicted_explosive_v3_fixed": predicted,
            "validation_category": classify_case(predicted),
            "before_edges_json": json.dumps(before_edges),
            "after_edges_json": json.dumps(after_edges),
        })

    return rows


def main():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    rows.extend(generate_ring_one_cut_cases())
    rows.extend(generate_ring_two_cut_cases())
    rows.extend(generate_chain_cases())

    df = pd.DataFrame(rows)

    # 検証候補として重要な順に並べる
    df = df.sort_values(
        by=[
            "predicted_explosive_v3_fixed",
            "topology_id",
            "probe_pair_distance",
            "largest_component_size",
            "after_spectral_entropy",
        ],
        ascending=[False, True, True, True, False],
    )

    df.to_csv(OUTPUT_CSV, index=False)

    print("====================================")
    print("PHASE7-E OUT-OF-SAMPLE VALIDATION DESIGN")
    print("====================================")
    print(f"Output: {OUTPUT_CSV}")
    print(f"Total candidates: {len(df)}")

    print("\n--- Candidate counts ---")
    print(df.groupby(["topology_id", "validation_category"]).size().reset_index(name="count").to_string(index=False))

    print("\n--- Predicted explosive candidates ---")
    show_cols = [
        "topology_id",
        "validation_sample_id",
        "cut_edges",
        "probe_edges",
        "probe_pair_distance",
        "component_sizes",
        "largest_component_size",
        "component_balance_score",
        "after_spectral_entropy",
        "spectral_component_basin",
        "topology_conditioned_probe_match",
        "predicted_explosive_v3_fixed",
    ]

    print(df[df["predicted_explosive_v3_fixed"] == True][show_cols].head(30).to_string(index=False))

    print("\n--- Recommended minimal validation set ---")
    recommended = []

    # predicted explosive 各 topology から最大5件
    for topology_id, g in df[df["predicted_explosive_v3_fixed"] == True].groupby("topology_id"):
        recommended.append(g.head(5))

    # non explosive / boundary 各 topology から数件
    for topology_id, g in df[df["predicted_explosive_v3_fixed"] == False].groupby("topology_id"):
        recommended.append(g.head(3))

    rec_df = pd.concat(recommended) if recommended else pd.DataFrame()

    print(rec_df[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()