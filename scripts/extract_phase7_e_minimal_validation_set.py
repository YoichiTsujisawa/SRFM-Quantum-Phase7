from pathlib import Path

import pandas as pd


PHASE7_DIR = Path(r"E:\SRFM_quantum_phase7")

INPUT_CSV = PHASE7_DIR / "results" / "phase7_e_validation_design.csv"
OUTPUT_CSV = PHASE7_DIR / "results" / "phase7_e_minimal_validation_set.csv"


def main():
    df = pd.read_csv(INPUT_CSV)

    selected = []

    # explosive expected
    explosive_plan = {
        "chain8_endpoint": 3,
        "ring8_one_edge_removed": 5,
        "ring8_two_edges_removed": 5,
    }

    for topology_id, n in explosive_plan.items():
        g = df[
            (df["topology_id"] == topology_id)
            & (df["predicted_explosive_v3_fixed"] == True)
        ].head(n)

        selected.append(g)

    # non-explosive expected
    non_plan = {
        "chain8_endpoint": 3,
        "ring8_one_edge_removed": 3,
        "ring8_two_edges_removed": 3,
    }

    for topology_id, n in non_plan.items():
        g = df[
            (df["topology_id"] == topology_id)
            & (df["predicted_explosive_v3_fixed"] == False)
        ].head(n)

        selected.append(g)

    out_df = pd.concat(selected, axis=0).reset_index(drop=True)

    out_df["phase7_e_validation_role"] = out_df["predicted_explosive_v3_fixed"].map({
        True: "positive_control_explosive_expected",
        False: "negative_control_non_explosive_expected",
    })

    out_df.to_csv(OUTPUT_CSV, index=False)

    print("====================================")
    print("PHASE7-E MINIMAL VALIDATION SET")
    print("====================================")
    print(f"Input : {INPUT_CSV}")
    print(f"Output: {OUTPUT_CSV}")
    print(f"Rows  : {len(out_df)}")

    print("\n--- Counts ---")
    print(
        out_df.groupby(
            ["topology_id", "phase7_e_validation_role"]
        ).size().reset_index(name="count").to_string(index=False)
    )

    show_cols = [
        "topology_id",
        "validation_sample_id",
        "phase7_e_validation_role",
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

    print("\n--- Minimal validation set ---")
    print(out_df[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()