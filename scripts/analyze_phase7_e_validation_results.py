from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


ROOT = Path(r"E:\SRFM_quantum_phase7")

RAW_DIR = ROOT / "results" / "raw" / "phase7_e_validation"
OUTPUT_CSV = ROOT / "results" / "phase7_e_validation_results.csv"
OUTPUT_SUMMARY = ROOT / "results" / "phase7_e_validation_summary.csv"

EXPLOSION_THRESHOLD = 0.20


# -------------------------
# utils
# -------------------------

def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_all_json_files(root: Path) -> List[Path]:
    return list(root.rglob("*.json"))


# -------------------------
# main
# -------------------------

def main():
    files = collect_all_json_files(RAW_DIR)

    rows = []

    for f in files:
        data = read_json(f)

        rows.append({
            "topology_id": data["topology_id"],
            "validation_sample_id": data["validation_sample_id"],
            "kind": data["kind"],
            "predicted_explosive": data["predicted_explosive_v3_fixed"],
            "validation_role": data["validation_role"],
            "abs_parity": data["summary"]["abs_parity"],
        })

    df = pd.DataFrame(rows)

    # pivot to baseline / ablation
    pivot = df.pivot_table(
        index=["topology_id", "validation_sample_id"],
        columns="kind",
        values="abs_parity",
    ).reset_index()

    pivot.columns.name = None

    pivot = pivot.rename(columns={
        "baseline": "abs_parity_baseline",
        "multi_ablation": "abs_parity_ablation",
    })

    # merge metadata
    meta = df.drop_duplicates(
        subset=["topology_id", "validation_sample_id"]
    )[
        ["topology_id", "validation_sample_id", "predicted_explosive", "validation_role"]
    ]

    out_df = pivot.merge(meta, on=["topology_id", "validation_sample_id"], how="left")

    # compute delta
    out_df["delta_abs_parity"] = (
        out_df["abs_parity_ablation"] - out_df["abs_parity_baseline"]
    )

    # actual label
    out_df["actual_explosive"] = out_df["delta_abs_parity"] >= EXPLOSION_THRESHOLD

    # confusion matrix
    tp = int(((out_df["predicted_explosive"] == True) & (out_df["actual_explosive"] == True)).sum())
    fp = int(((out_df["predicted_explosive"] == True) & (out_df["actual_explosive"] == False)).sum())
    tn = int(((out_df["predicted_explosive"] == False) & (out_df["actual_explosive"] == False)).sum())
    fn = int(((out_df["predicted_explosive"] == False) & (out_df["actual_explosive"] == True)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    accuracy = (tp + tn) / len(out_df) if len(out_df) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    summary = pd.DataFrame([{
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "f1": f1,
        "threshold": EXPLOSION_THRESHOLD,
        "n_samples": len(out_df),
    }])

    # save
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False)
    summary.to_csv(OUTPUT_SUMMARY, index=False)

    # -------------------------
    # print
    # -------------------------

    print("====================================")
    print("PHASE7-E VALIDATION ANALYSIS")
    print("====================================")
    print(f"Samples: {len(out_df)}")

    print("\n--- Metrics ---")
    print(summary.to_string(index=False))

    print("\n--- True Positives ---")
    print(out_df[
        (out_df["predicted_explosive"] == True)
        & (out_df["actual_explosive"] == True)
    ].to_string(index=False))

    print("\n--- False Positives ---")
    print(out_df[
        (out_df["predicted_explosive"] == True)
        & (out_df["actual_explosive"] == False)
    ].to_string(index=False))

    print("\n--- False Negatives ---")
    print(out_df[
        (out_df["predicted_explosive"] == False)
        & (out_df["actual_explosive"] == True)
    ].to_string(index=False))

    print("\n--- True Negatives ---")
    print(out_df[
        (out_df["predicted_explosive"] == False)
        & (out_df["actual_explosive"] == False)
    ].to_string(index=False))


if __name__ == "__main__":
    main()