from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple


PHASE7_ROOT = Path(r"E:\SRFM_quantum_phase7")

INPUT_SPECS = PHASE7_ROOT / "results" / "phase7_e_validation_specs.json"

CIRCUITS_DIR = PHASE7_ROOT / "circuits"
OUT_DIR = CIRCUITS_DIR / "phase7_e_validation"
CATALOG_PATH = CIRCUITS_DIR / "phase7_e_validation_catalog.json"


SHOTS = 4096
SEED = 42
BASIS = "X"
NOISE_SCALE = 1.0

N_QUBITS = 8

LAYER_A_RX_SCALE = 1.00
LAYER_A_RY_SCALE = 1.00
LAYER_B_RX_SCALE = 0.85
LAYER_B_RY_SCALE = 0.85

PROFILE_WEIGHTS_8 = [1.00, 0.85, 0.70, 0.60, 0.60, 0.70, 0.85, 1.00]


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def chain_edges(n: int) -> List[Tuple[int, int]]:
    return [(i, i + 1) for i in range(n - 1)]


def ring_edges(n: int) -> List[Tuple[int, int]]:
    return [(i, (i + 1) % n) for i in range(n)]


def edge_definition(edges: List[Tuple[int, int]]) -> Dict[str, List[int]]:
    return {f"e{i}": [int(a), int(b)] for i, (a, b) in enumerate(edges)}


def remove_edges_by_names(edge_def: Dict[str, List[int]], names: List[str]) -> Dict[str, List[int]]:
    remove = set(names)
    return {k: v for k, v in edge_def.items() if k not in remove}


def topology_class_for(topology_id: str) -> str:
    if topology_id == "chain8_endpoint":
        return "path"
    if topology_id == "ring8_one_edge_removed":
        return "broken_cycle_one_cut"
    if topology_id == "ring8_two_edges_removed":
        return "broken_cycle_two_cuts"
    return "unknown"


def interpolation_index_for(topology_id: str) -> int:
    if topology_id == "ring8_one_edge_removed":
        return 1
    if topology_id == "ring8_two_edges_removed":
        return 2
    if topology_id == "chain8_endpoint":
        return 4
    return -1


def ratios_for(topology_id: str):
    if topology_id == "chain8_endpoint":
        return 0.50, 0.50
    return 0.62, 0.38


def make_spec(
    *,
    circuit_id: str,
    topology_id: str,
    topology_class: str,
    interpolation_index: int,
    interpolation_label: str,
    validation_sample_id: str,
    validation_role: str,
    predicted_explosive_v3_fixed: bool,
    expected_category: str,
    n_qubits: int,
    edge_def: Dict[str, List[int]],
    kind: str,
    dropped_edges: List[str],
    rx_ratio: float,
    ry_ratio: float,
) -> Dict:
    return {
        "phase": "Phase7-E",
        "test_target": "out_of_sample_validation",
        "circuit_id": circuit_id,
        "topology_id": topology_id,
        "topology_class": topology_class,
        "interpolation_index": interpolation_index,
        "interpolation_label": interpolation_label,
        "sample_id": validation_sample_id,
        "validation_sample_id": validation_sample_id,
        "validation_role": validation_role,
        "predicted_explosive_v3_fixed": predicted_explosive_v3_fixed,
        "expected_category": expected_category,
        "n_qubits": n_qubits,
        "kind": kind,
        "ablation": None if kind == "baseline" else {
            "type": "multi_edge_drop",
            "perturbation_order": len(dropped_edges),
            "dropped_edges": dropped_edges,
            "dropped_edge_qubits": [edge_def[e] for e in dropped_edges],
        },
        "rx_ratio": rx_ratio,
        "ry_ratio": ry_ratio,
        "edge_definition": edge_def,
        "profile_weights": PROFILE_WEIGHTS_8,
        "layer_scales": {
            "layer_A_rx": LAYER_A_RX_SCALE,
            "layer_A_ry": LAYER_A_RY_SCALE,
            "layer_B_rx": LAYER_B_RX_SCALE,
            "layer_B_ry": LAYER_B_RY_SCALE,
        },
        "measurement_basis": BASIS,
        "shots": SHOTS,
        "seed": SEED,
        "noise_scale": NOISE_SCALE,
        "target_bitstring": "1" * n_qubits,
        "notes": {
            "initial_h_gate": False,
            "source": "phase7_e_validation_specs.json",
            "v3_rule_status": "fixed_before_measurement",
            "purpose": "Out-of-sample validation of Phase7 v3 explosive response prediction rule.",
        },
    }


def main() -> None:
    full_ring_def = edge_definition(ring_edges(N_QUBITS))
    full_chain_def = edge_definition(chain_edges(N_QUBITS))

    validation_specs = read_json(INPUT_SPECS)

    entries = []

    for v in validation_specs:
        topology_id = v["topology_id"]
        validation_sample_id = v["validation_sample_id"]
        cut_edges = v["cut_edges"]
        probe_edges = v["probe_edges"]

        if topology_id == "chain8_endpoint":
            base_edge_def = full_chain_def
        elif topology_id in ["ring8_one_edge_removed", "ring8_two_edges_removed"]:
            base_edge_def = remove_edges_by_names(full_ring_def, cut_edges)
        else:
            raise ValueError(f"Unsupported topology_id: {topology_id}")

        rx_ratio, ry_ratio = ratios_for(topology_id)

        topology_class = topology_class_for(topology_id)
        interpolation_index = interpolation_index_for(topology_id)

        baseline_circuit_id = f"phase7_e_{topology_id}_{validation_sample_id}_baseline"

        probe_label = "_".join(probe_edges)
        ablation_circuit_id = (
            f"phase7_e_{topology_id}_{validation_sample_id}"
            f"_k{len(probe_edges)}_{probe_label}"
        )

        entries.append(
            make_spec(
                circuit_id=baseline_circuit_id,
                topology_id=topology_id,
                topology_class=topology_class,
                interpolation_index=interpolation_index,
                interpolation_label=topology_id,
                validation_sample_id=validation_sample_id,
                validation_role=v["validation_role"],
                predicted_explosive_v3_fixed=bool(v["predicted_explosive_v3_fixed"]),
                expected_category=v["expected_category"],
                n_qubits=N_QUBITS,
                edge_def=base_edge_def,
                kind="baseline",
                dropped_edges=[],
                rx_ratio=rx_ratio,
                ry_ratio=ry_ratio,
            )
        )

        entries.append(
            make_spec(
                circuit_id=ablation_circuit_id,
                topology_id=topology_id,
                topology_class=topology_class,
                interpolation_index=interpolation_index,
                interpolation_label=topology_id,
                validation_sample_id=validation_sample_id,
                validation_role=v["validation_role"],
                predicted_explosive_v3_fixed=bool(v["predicted_explosive_v3_fixed"]),
                expected_category=v["expected_category"],
                n_qubits=N_QUBITS,
                edge_def=base_edge_def,
                kind="multi_ablation",
                dropped_edges=probe_edges,
                rx_ratio=rx_ratio,
                ry_ratio=ry_ratio,
            )
        )

    catalog = {
        "project": "SRFM Quantum Phase 7",
        "phase": "Phase7-E",
        "title": "Out-of-Sample Validation Catalog",
        "description": (
            "Phase7-E validates the fixed v3 explosive-response prediction rule "
            "using new validation samples not used during rule discovery."
        ),
        "entries": entries,
        "global_settings": {
            "n_qubits": N_QUBITS,
            "shots": SHOTS,
            "seed": SEED,
            "basis": BASIS,
            "noise_scale": NOISE_SCALE,
            "profile_weights_8": PROFILE_WEIGHTS_8,
            "layer_A_scale": 1.00,
            "layer_B_scale": 0.85,
            "initial_h_gate": False,
        },
        "validation_design": {
            "n_validation_samples": len(validation_specs),
            "paired_baseline_and_probe": True,
            "n_total_specs": len(entries),
            "v3_rule_fixed_before_measurement": True,
        },
    }

    write_json(CATALOG_PATH, catalog)

    for spec in entries:
        out_dir = OUT_DIR / spec["topology_id"] / spec["validation_sample_id"]
        write_json(out_dir / f"{spec['circuit_id']}.json", spec)

    print("====================================")
    print("PHASE7-E VALIDATION CATALOG GENERATED")
    print("====================================")
    print(f"Input specs : {INPUT_SPECS}")
    print(f"Catalog     : {CATALOG_PATH}")
    print(f"Spec dir    : {OUT_DIR}")
    print(f"Samples     : {len(validation_specs)}")
    print(f"Specs       : {len(entries)}")

    counts = {}
    for spec in entries:
        key = (spec["topology_id"], spec["kind"], spec["expected_category"])
        counts[key] = counts.get(key, 0) + 1

    print("\n--- Counts ---")
    for key, count in sorted(counts.items()):
        print(f"{key}: {count}")


if __name__ == "__main__":
    main()