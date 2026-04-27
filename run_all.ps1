# ====================================
# SRFM Quantum Phase7 Full Pipeline
# ====================================

$ROOT = "E:\SRFM_quantum_phase7"
$PY = "$ROOT\.venv\Scripts\python.exe"

Write-Host "=== Phase7 Pipeline Start ==="

& $PY "$ROOT\scripts\run_phase7_e_validation_scan.py"
& $PY "$ROOT\scripts\analyze_phase7_e_validation_results.py"
& $PY "$ROOT\scripts\analyze_phase7_fp_vs_tp_profile_alignment.py"
& $PY "$ROOT\scripts\analyze_phase7_directional_profile_gradient.py"

& $PY "$ROOT\scripts\predict_explosion_v7.py"

& $PY "$ROOT\scripts\make_phase7_interim_summary_pdf.py"

Write-Host "=== Phase7 Pipeline Complete ==="