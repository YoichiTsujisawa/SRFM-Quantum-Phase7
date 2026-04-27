SRFM Quantum Phase 7

Geometric–Energetic Mechanism of Explosive Response

# SRFM Quantum Phase 7

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19827737.svg)](https://doi.org/10.5281/zenodo.19827737)

Geometric–Energetic Mechanism of Explosive Response

---

## Overview

This repository contains the Phase 7 study of the SRFM (Self-Regulating Field Model) applied to discrete quantum graph systems.

We demonstrate that explosive response is not stochastic, but a deterministic instability emerging from:

- graph topology
- energy (profile weight) alignment
- directional gradient interference

This establishes a structural instability principle for SRFM in discrete systems.

---

## Key Result

Explosion occurs when:

"local energy-gradient interference exceeds confinement capacity"

This is formalized via an instability functional:

I(G) = f(local_geometry, energy_alignment, gradient_structure)

Explosion occurs when:

I(G) > I_c

---

## Reproducibility

This repository is fully reproducible via run_all.ps1.

Run the full pipeline with:

run_all.ps1

Alternatively, individual steps can be executed:

python run_phase7_e_validation_scan.py
python analyze_phase7_e_validation_results.py
python analyze_phase7_fp_vs_tp_profile_alignment.py
python analyze_phase7_directional_profile_gradient.py
python predict_explosion_v7.py
python make_phase7_interim_summary_pdf.py

---

## Repository Structure

SRFM_QUANTUM_PHASE7/

- paper/
  - phase7_interim_summary.pdf
  - phase7_interim_summary.md

- figures/
  - figure3_topology_structure.png
  - figure4_energy_alignment.png
  - figure5_gradient_interference.png

- circuits/
  - validation circuit definitions

- results/
  - processed experiment outputs

- scripts/
  - full reproducibility pipeline

- spectra/
  - spectral analysis outputs

---

## Requirements

See requirements.txt

---

## Author

Yoichi Tsujisawa

---

## License

MIT License

---

## Citation

If you use this work, please cite via Zenodo DOI (to be assigned).