from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error


ROOT = Path(r"E:\SRFM_quantum_phase7")

CATALOG_PATH = ROOT / "circuits" / "phase7_e_validation_catalog.json"
OUT_ROOT = ROOT / "results" / "raw" / "phase7_e_validation"


BASE_P1 = 0.0015
BASE_P2 = 0.015
BASE_READOUT_E01 = 0.015
BASE_READOUT_E10 = 0.020


# -------------------------
# utils
# -------------------------

def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def ordered_edges(edge_def: Dict[str, List[int]]):
    keys = sorted(edge_def.keys(), key=lambda x: int(x[1:]))
    return [(k, edge_def[k]) for k in keys]


# -------------------------
# noise
# -------------------------

def build_noise(noise_scale: float, n: int):
    if noise_scale == 0:
        return None

    nm = NoiseModel()

    p1 = BASE_P1 * noise_scale
    p2 = BASE_P2 * noise_scale

    nm.add_all_qubit_quantum_error(
        depolarizing_error(p1, 1),
        ["rx", "ry", "rz", "h", "sx"],
    )
    nm.add_all_qubit_quantum_error(
        depolarizing_error(p2, 2),
        ["cz", "cx"],
    )

    ro = ReadoutError([
        [1 - BASE_READOUT_E01, BASE_READOUT_E01],
        [BASE_READOUT_E10, 1 - BASE_READOUT_E10],
    ])

    for q in range(n):
        nm.add_readout_error(ro, [q])

    return nm


# -------------------------
# circuit build
# -------------------------

def build_circuit(spec: Dict[str, Any]) -> QuantumCircuit:
    n = spec["n_qubits"]
    qc = QuantumCircuit(n, n)

    base_rx = math.pi * spec["rx_ratio"]
    base_ry = math.pi * spec["ry_ratio"]

    dropped = set()
    if spec["ablation"]:
        dropped = set(spec["ablation"]["dropped_edges"])

    edges = ordered_edges(spec["edge_definition"])

    # layer A
    for q in range(n):
        w = spec["profile_weights"][q]
        qc.rx(base_rx * w * spec["layer_scales"]["layer_A_rx"], q)
        qc.ry(base_ry * w * spec["layer_scales"]["layer_A_ry"], q)

    for name, (a, b) in edges:
        if name not in dropped:
            qc.cz(a, b)

    # layer B
    for q in range(n):
        w = spec["profile_weights"][q]
        qc.rx(base_rx * w * spec["layer_scales"]["layer_B_rx"], q)
        qc.ry(base_ry * w * spec["layer_scales"]["layer_B_ry"], q)

    for name, (a, b) in edges:
        if name not in dropped:
            qc.cz(a, b)

    # X basis
    for q in range(n):
        qc.h(q)

    qc.measure(range(n), range(n))

    return qc


# -------------------------
# metrics
# -------------------------

def summarize(counts, target):
    total = sum(counts.values())
    probs = {k.replace(" ", ""): v / total for k, v in counts.items()}

    signed = 0
    for bit, p in probs.items():
        parity = 1 if bit.count("1") % 2 == 0 else -1
        signed += parity * p

    abs_p = abs(signed)
    ent = -sum(p * math.log2(p) for p in probs.values() if p > 0)

    return {
        "target_probability": probs.get(target, 0),
        "abs_parity": abs_p,
        "signed_parity": signed,
        "entropy_bits": ent,
    }


# -------------------------
# main
# -------------------------

def main():
    cat = read_json(CATALOG_PATH)
    specs = cat["entries"]

    print("====================================")
    print("PHASE7-E VALIDATION SCAN")
    print("====================================")
    print(f"Specs: {len(specs)}")

    for i, spec in enumerate(specs, 1):
        print(f"[{i}/{len(specs)}] {spec['circuit_id']}")

        qc = build_circuit(spec)

        noise = build_noise(spec["noise_scale"], spec["n_qubits"])
        backend = AerSimulator(
            noise_model=noise,
            seed_simulator=spec["seed"],
        )

        tqc = transpile(qc, backend, seed_transpiler=spec["seed"])
        result = backend.run(tqc, shots=spec["shots"]).result()
        counts = result.get_counts()

        s = summarize(counts, spec["target_bitstring"])

        out = {
            "phase": "Phase7-E",
            "circuit_id": spec["circuit_id"],
            "topology_id": spec["topology_id"],
            "validation_sample_id": spec["validation_sample_id"],
            "validation_role": spec["validation_role"],
            "expected_category": spec["expected_category"],
            "predicted_explosive_v3_fixed": spec["predicted_explosive_v3_fixed"],
            "kind": spec["kind"],
            "k": 0 if spec["ablation"] is None else spec["ablation"]["perturbation_order"],
            "summary": s,
        }

        out_path = (
            OUT_ROOT
            / spec["topology_id"]
            / spec["validation_sample_id"]
            / f"{spec['circuit_id']}.json"
        )

        write_json(out_path, out)

        print(f"    abs_parity={s['abs_parity']:.6f}")

    print("DONE")


if __name__ == "__main__":
    main()