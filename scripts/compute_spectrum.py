import ast
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx


PHASE6_DIR = Path(r"E:\SRFM_QUANTUM_PHASE6")
PHASE7_DIR = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = PHASE6_DIR / "data" / "tables" / "phase6_b2_configuration_features.csv"
OUTPUT_CSV = PHASE7_DIR / "spectra" / "phase7_spectrum_summary.csv"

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
    """
    Example:
    s0_cut_e7_e3_probe_e0_e4 -> ['e7', 'e3']
    s0_probe_e2_e4 -> []
    """
    match = re.search(r"cut_(.*?)_probe", str(sample_id))
    if not match:
        return []

    return [
        part for part in match.group(1).split("_")
        if part.startswith("e")
    ]


def get_base_edges(topology_id):
    topology_id = str(topology_id)

    if "ring8" in topology_id:
        return RING8_EDGES

    if "chain8" in topology_id:
        return CHAIN8_EDGES

    raise ValueError(f"Unknown topology_id: {topology_id}")


def same_edge(a, b):
    return tuple(a) == tuple(b) or tuple(a) == tuple(reversed(b))


def build_before_edges(row):
    base_edges = get_base_edges(row["topology_id"])
    cut_edges = set(parse_cut_edges(row["sample_id"]))

    before_edges = [
        edge for edge_id, edge in base_edges.items()
        if edge_id not in cut_edges
    ]

    return before_edges


def build_after_edges(row):
    before_edges = build_before_edges(row)
    dropped_edges = parse_dropped_edges(row["dropped_edge_qubits"])

    after_edges = [
        edge for edge in before_edges
        if not any(same_edge(edge, dropped) for dropped in dropped_edges)
    ]

    return after_edges


def build_graph(edges):
    G = nx.Graph()
    G.add_nodes_from(range(N_QUBITS))
    G.add_edges_from(edges)
    return G


def laplacian_spectrum(G):
    L = nx.laplacian_matrix(G).toarray().astype(float)
    eigvals = np.linalg.eigvalsh(L)
    eigvals = np.sort(np.real(eigvals))
    return eigvals


def spectral_entropy(eigvals, eps=1e-12):
    vals = np.array(eigvals, dtype=float)
    vals = vals[vals > eps]

    if len(vals) == 0:
        return 0.0

    p = vals / vals.sum()
    return float(-np.sum(p * np.log2(p + eps)))


def summarize_spectrum(eigvals):
    zero_mult = int(np.sum(np.isclose(eigvals, 0.0, atol=1e-9)))

    lambda1 = float(eigvals[0])
    lambda2 = float(eigvals[1])
    lambda_max = float(eigvals[-1])

    return {
        "lambda1": lambda1,
        "lambda2": lambda2,
        "lambda_max": lambda_max,
        "eigenvalue_mean": float(np.mean(eigvals)),
        "eigenvalue_variance": float(np.var(eigvals)),
        "eigenvalue_spread": float(lambda_max - lambda1),
        "zero_eigenvalue_multiplicity": zero_mult,
        "spectral_entropy": spectral_entropy(eigvals),
        "spectrum_json": json.dumps([float(x) for x in eigvals]),
    }


def main():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    rows = []

    for _, row in df.iterrows():
        before_edges = build_before_edges(row)
        after_edges = build_after_edges(row)

        G_before = build_graph(before_edges)
        G_after = build_graph(after_edges)

        eig_before = laplacian_spectrum(G_before)
        eig_after = laplacian_spectrum(G_after)

        before_summary = summarize_spectrum(eig_before)
        after_summary = summarize_spectrum(eig_after)

        out = row.to_dict()

        out["before_edges_json"] = json.dumps(before_edges)
        out["after_edges_json"] = json.dumps(after_edges)

        out["before_edge_count"] = len(before_edges)
        out["after_edge_count"] = len(after_edges)

        for key, value in before_summary.items():
            out[f"before_{key}"] = value

        for key, value in after_summary.items():
            out[f"after_{key}"] = value

        out["delta_lambda2"] = out["after_lambda2"] - out["before_lambda2"]
        out["delta_lambda_max"] = out["after_lambda_max"] - out["before_lambda_max"]
        out["delta_eigenvalue_variance"] = (
            out["after_eigenvalue_variance"] - out["before_eigenvalue_variance"]
        )
        out["delta_eigenvalue_spread"] = (
            out["after_eigenvalue_spread"] - out["before_eigenvalue_spread"]
        )
        out["delta_spectral_entropy"] = (
            out["after_spectral_entropy"] - out["before_spectral_entropy"]
        )
        out["delta_zero_eigenvalue_multiplicity"] = (
            out["after_zero_eigenvalue_multiplicity"]
            - out["before_zero_eigenvalue_multiplicity"]
        )

        rows.append(out)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_CSV, index=False)

    print("====================================")
    print("PHASE7 SPECTRUM COMPUTATION")
    print("====================================")
    print(f"Input : {INPUT_CSV}")
    print(f"Output: {OUTPUT_CSV}")
    print(f"Rows  : {len(out_df)}")

    print("\nPreview:")
    preview_cols = [
        "topology_id",
        "sample_id",
        "before_edge_count",
        "after_edge_count",
        "before_lambda2",
        "after_lambda2",
        "delta_lambda2",
        "before_spectral_entropy",
        "after_spectral_entropy",
        "delta_spectral_entropy",
        "delta_abs_parity",
        "is_explosive",
    ]

    existing_cols = [c for c in preview_cols if c in out_df.columns]
    print(out_df[existing_cols].to_string(index=False))


if __name__ == "__main__":
    main()