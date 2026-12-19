#!/usr/bin/env bash
set -euo pipefail

# Cloud-aware end-to-end reproduction pipeline for GreenBook-FinRAG (v1.0.1, 28y 1998-2025).
#
# Usage:
#   RUN_ENV=cloud bash run_all.sh              # Cloud-safe verification, validation, leakage audit,
#                                              # unified evaluation from saved predictions, manifests,
#                                              # 4 ACL figures, unit tests, and PDF build (zero MPS/Ollama)
#   RUN_ENV=cloud RUN_TRAIN=1 bash run_all.sh  # Also re-run FinBERT, DualTrackBiEncoder, and supervised models
#   RUN_ENV=cloud RUN_LLM=1 bash run_all.sh    # Also call cloud vLLM / Vertex endpoint (requires LLM_API_BASE)
#   RUN_ENV=local RUN_TRAIN=1 RUN_LLM=1 bash run_all.sh
#                                              # Local-only developer run (allows local MPS/Ollama)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

export RUN_ENV="${RUN_ENV:-cloud}"
if [[ "$(uname -s)" == "Darwin" ]]; then
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
fi

PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$(command -v python3)"
fi
PLOT_PYTHON="${PLOT_PYTHON:-/opt/anaconda3/bin/python3}"
if [[ ! -x "$PLOT_PYTHON" ]]; then
  PLOT_PYTHON="$PYTHON"
fi

echo "=== [0/8] Runtime Configuration (RUN_ENV=${RUN_ENV}) ==="
"$PYTHON" -c "from src.runtime import runtime_metadata; import json; print(json.dumps(runtime_metadata(), indent=2))"

echo "=== [1/8] Versioned Data Cleaning & Loud Validation (v1.0.1, 1998-2025) ==="
if [[ "${RUN_INGEST:-0}" == "1" || ! -f data/processed/v1/processed_dataset.csv ]]; then
  "$PYTHON" -m src.data_cleaning
else
  echo "Using frozen data/processed/v1/processed_dataset.csv (set RUN_INGEST=1 to re-ingest)."
fi
"$PYTHON" -m src.validate_data

echo "=== [2/8] Optional Compute Training & Controlled LLM Suite ==="
if [[ "${RUN_TRAIN:-0}" == "1" ]]; then
  "$PYTHON" -m src.event_study
  "$PYTHON" -m src.retrieval_train
  "$PYTHON" -m src.forecast_models
else
  echo "Using saved results/{event_study_and_infogap,retrieval_evaluation,supervised_models_summary}.json (set RUN_TRAIN=1 to retrain)."
fi

if [[ "${RUN_LLM:-0}" == "1" ]]; then
  "$PYTHON" -m src.llm_experiments --out results/qwen25_predictions.csv
else
  echo "Using saved results/qwen25_predictions.csv (set RUN_LLM=1 to re-query Qwen2.5-7B)."
fi

echo "=== [3/8] TA Rule 5 Auditable Example (2024-01-17) ==="
"$PYTHON" -m src.auditable_example

echo "=== [4/8] TA Rule 3 Full-Corpus Leakage Diagnostic (0/663 gated vs 363/669 ungated) ==="
"$PYTHON" -m src.leakage_test | tail -n 10

echo "=== [5/8] Master Unified Statistical Evaluator (v1.0.1) ==="
"$PYTHON" -m src.evaluate_v1 --out results/evaluation_metrics.json --log data/evaluation_log.txt

echo "=== [6/8] Cloud & Local Reproducibility Manifests ==="
"$PYTHON" scripts/build_reproducibility_manifest.py

echo "=== [7/8] Regenerate 7 ACL & Presentation Figures & Verified LaTeX Numbers ==="
"$PLOT_PYTHON" scripts/generate_artifacts.py

echo "=== [8/8] Unit, Cleaning, Leakage, HAC & Cloud-Portability Tests ==="
"$PYTHON" -m unittest discover -s tests -v

if command -v tectonic >/dev/null 2>&1 && [[ -f report/final_report.tex ]]; then
  echo "=== [Bonus 1/2] Compiling report/final_report.pdf with tectonic ==="
  (cd report && tectonic final_report.tex)
  echo "=== [Bonus 2/2] Full-Table & Full-Text Numeric Audit (scripts/audit_report_numbers.py) ==="
  "$PYTHON" scripts/audit_report_numbers.py
fi

echo "=== ALL PIPELINE STEPS COMPLETED SUCCESSFULLY (RUN_ENV=${RUN_ENV}) ==="
