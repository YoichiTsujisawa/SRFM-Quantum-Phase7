from pathlib import Path

ROOT = Path(r"E:\SRFM_quantum_phase7")

DOCS_DIR = ROOT / "docs"
OUTPUT_MD = DOCS_DIR / "phase7_interim_summary.md"

FIG3 = "../figures/figure3_topology_structure.png"
FIG4 = "../figures/figure4_energy_alignment.png"
FIG5 = "../figures/figure5_gradient_interference.png"

CONTENT = f"""# SRFM Quantum Phase 7

## Geometric–Energetic Mechanism of Explosive Response

---

## Abstract

We demonstrate that explosive response in discrete quantum systems is not a random or purely empirical phenomenon, but a structurally determined instability governed by the interaction between topology, energy distribution, and local gradient structure.

Through controlled experiments on n=8 graph-based quantum circuits, we establish that explosive behavior emerges when local energy-gradient interference exceeds the confinement capacity imposed by the underlying graph structure.

This is not merely a classification rule, but a structural instability principle.

---

## 1. Introduction

Explosive responses in quantum circuit dynamics can appear irregular, noise-sensitive, or topology-dependent. In Phase 6, we observed that chain-like structures tend to amplify response, ring-like structures tend to suppress response, and intermediate fragmented structures can produce explosive response.

Phase 7 investigates the mechanism behind this behavior.

We show that the response is governed by a coupled structure:

- graph fragmentation
- local interaction geometry
- profile-weight energy alignment
- directional gradient interference

Together, these define an operational instability mechanism within the Self-Regulating Field Model (SRFM).

---

## 2. Experimental Setting

We consider n=8 graph-based quantum circuits.

Each graph consists of:

- nodes representing qubits
- edges representing entangling interactions
- cut edges representing structural removals
- probe edges representing tested local perturbations
- profile weights representing spatially distributed energy

The primary response metric is:

delta_abs_parity = abs_parity_after_probe - abs_parity_baseline

An explosive response is defined as:

delta_abs_parity >= 0.20

---

## 3. Structural Regimes

Explosive response appears in the intermediate fragmentation regime.

![Figure 3](%s)

Figure 3. Structural fragmentation determines propagation, explosive, and confinement regimes.

---

## 4. Energy Alignment

Energy alignment determines whether amplification occurs.

![Figure 4](%s)

Figure 4. Energy alignment determines whether local structure leads to amplification.

---

## 5. Gradient Structure

Gradient interference determines explosion.

![Figure 5](%s)

Figure 5. Directional profile-gradient structure distinguishes explosive and non-explosive cases.

---

## 6. Instability Functional

I(G) = f(local_geometry, energy_alignment, gradient_structure)

Explosion occurs when:

I(G) > I_c

---

## 7. Mechanism

Explosion is triggered when local energy-gradient interference exceeds graph confinement capacity.

---

## 8. SRFM Interpretation

This provides the first operational definition of SRFM instability in discrete quantum systems.

---

## 9. Generalization

The mechanism is local and is expected to generalize to larger graphs.

---

## 10. Conclusion

SRFM explosive response emerges when local energy-gradient interference exceeds confinement capacity.

---

## Key Insight

Structure determines where instability can occur.  
Energy determines whether it activates.  
Gradient interference determines whether it explodes.
""" % (FIG3, FIG4, FIG5)


def main():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MD.write_text(CONTENT, encoding="utf-8")

    print("PHASE7 INTERIM SUMMARY GENERATED")
    print(f"Output: {OUTPUT_MD}")


if __name__ == "__main__":
    main()