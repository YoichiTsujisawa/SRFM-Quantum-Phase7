import json
from pathlib import Path

import pandas as pd


PHASE7_DIR = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = PHASE7_DIR / "results" / "phase7_e_minimal_validation_set.csv"

OUTPUT_JSON = PHASE7_DIR / "results" / "phase7_e_validation_specs.json"
OUTPUT_CSV = PHASE7_DIR / "results" / "phase7_e_validation_specs.csv"


def parse_edges(value):
    if pd.isna(value) or str(value).strip() == "":
        return []
    return [x.strip() for x in str(value).split(",") if x.strip()]


def main():
    df = pd.read_csv(INPUT_CSV)

    specs = []

    for _, row in df.iterrows():
        spec = {
            "phase": "phase7_e_out_of_sample_validation",
            "topology_id": row["topology_id"],
            "validation_sample_id": row["validation_sample_id"],
            "cut_edges": parse_edges(row["cut_edges"]),
            "probe_edges": parse_edges(row["probe_edges"]),
            "predicted_explosive_v3_fixed": bool(row["predicted_explosive_v3_fixed"]),
            "validation_role": row["phase7_e_validation_role"],
            "expected_category": (
                "explosive_expected"
                if bool(row["predicted_explosive_v3_fixed"])
                else "non_explosive_expected"
            ),
            "probe_pair_distance": int(row["probe_pair_distance"]),
            "component_sizes": row["component_sizes"],
            "largest_component_size": int(row["largest_component_size"]),
            "component_balance_score": float(row["component_balance_score"]),
            "after_spectral_entropy": float(row["after_spectral_entropy"]),
            "spectral_component_basin": bool(row["spectral_component_basin"]),
            "topology_conditioned_probe_match": bool(row["topology_conditioned_probe_match"]),
        }

        specs.append(spec)

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(specs, f, indent=2, ensure_ascii=False)

    pd.DataFrame(specs).to_csv(OUTPUT_CSV, index=False)

    print("====================================")
    print("PHASE7-E VALIDATION SPECS BUILT")
    print("====================================")
    print(f"Input : {INPUT_CSV}")
    print(f"JSON  : {OUTPUT_JSON}")
    print(f"CSV   : {OUTPUT_CSV}")
    print(f"Specs : {len(specs)}")

    print("\n--- Preview ---")
    preview_cols = [
        "topology_id",
        "validation_sample_id",
        "cut_edges",
        "probe_edges",
        "predicted_explosive_v3_fixed",
        "validation_role",
        "probe_pair_distance",
        "component_sizes",
    ]

    print(pd.DataFrame(specs)[preview_cols].to_string(index=False))


if __name__ == "__main__":
    main()