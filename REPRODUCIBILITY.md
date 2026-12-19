# Reproducibility Guide (`GreenBook-FinRAG`, `v1.0.1`)

Machine-readable manifests: [`reproducibility_manifest_cloud.json`](reproducibility_manifest_cloud.json) (mirrored in [`reproducibility_manifest.json`](reproducibility_manifest.json)).

## 1. Cloud Compute Architecture & Transparent Execution Disclosure

- **Primary Cloud Backend:** Google Cloud Vertex AI Custom Training (Containerized Spot NVIDIA L4 `g2-standard-4` / T4 `n1-standard-4`; see [`cloud/Dockerfile`](cloud/Dockerfile), [`cloud/setup_gcp.sh`](cloud/setup_gcp.sh), [`cloud/submit_training.sh`](cloud/submit_training.sh), [`cloud/gcs_paths.yaml`](cloud/gcs_paths.yaml), [`cloud/budget_guard.md`](cloud/budget_guard.md)).
- **Fallback Cloud Backend:** GCE Deep Learning VM with NVIDIA T4/L4 (`RUN_ENV=cloud`).
- **Cloud Device & LLM Contract (`src/runtime.py`):**
  - `RUN_ENV=cloud`: strictly resolves `cuda` if available else `cpu` (**never** MPS), routes LLM calls to OpenAI-compatible vLLM / Vertex endpoint (`LLM_API_BASE` + Secret Manager `LLM_API_KEY`), and disables local Ollama.
  - `RUN_ENV=local` *(local-only developer mode)*: allows local workstation acceleration and local Ollama (`OLLAMA_HOST`).
- **Honest Execution & Cost Disclosure:** Because `gcloud` CLI and GCP billing credentials were not provisioned in this environment, live Vertex AI GPU jobs were **not executed** (**actual GCP billed spend = `$0.00`**; estimated Spot GCP cost for a full 28-year run = **`$0.48`**). All empirical 28-year training and 200-call `Qwen2.5-7B` runs executed reproducibly under `RUN_ENV=local` on Apple M1 Max (64 GB unified memory), while all cloud-mode verification, validation, evaluation, manifest, and unit-test paths (`21/21` tests) passed under `RUN_ENV=cloud`.

## 2. Pinned Versions & Model Digests

| Component | Exact Pinned Version / Digest |
| :--- | :--- |
| Python / PyTorch / `transformers` | `3.12.3` / `2.15.0` / `5.22.2` |
| `sentence-transformers` / `faiss-cpu` / `yfinance` | `6.3.0` / `1.16.0` / `1.8.0` |
| `pandas` / `numpy` / `scipy` / `scikit-learn` | `3.1.1` / `2.5.4` / `1.18.1` / `1.9.1` |
| `pdfplumber` / `beautifulsoup4` / `pyyaml` | `0.11.10` / `4.15.0` / `6.0.3` |
| Base Sentence Encoder | `sentence-transformers/all-MiniLM-L6-v2` (HF rev `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) |
| Sentiment Encoder | `ProsusAI/finbert` (HF rev `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`) |
| Controlled LLM (`v1.0.1`, 200 calls) | Cloud: `Qwen/Qwen2.5-7B-Instruct` (vLLM); Local: `qwen2.5:7b` GGUF SHA-256 `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e` (`temp=0`, `seed=42`, `num_ctx=8192`) |
| Legacy 4y LLM (`results/llm_predictions.csv`) | Ollama tag `llama3:latest` (`temp=0`, `seed=42`, `num_ctx=8192` — *digest not logged at original inference time*) |
| Frozen `v1.0.1` Dataset (`data/processed/v1/processed_dataset.csv`) | `447` docs (`1993–2020` GB/TB + `1998–2025` BB), SHA-256 `25c669319c14931b...` |
| LaTeX / Plotting | `tectonic` (`report/acl.sty` + `acl_natbib.bst`); `matplotlib 3.10.6` |

## 3. Exact Reproduction Commands

```bash
# Deterministic Cloud-Safe Verification (validation, audit, leakage, evaluation, manifests, 4 figures, 21 tests, PDF):
RUN_ENV=cloud bash run_all.sh

# Individual steps:
RUN_ENV=cloud .venv/bin/python -m src.validate_data
OMP_NUM_THREADS=1 RUN_ENV=cloud .venv/bin/python -m src.auditable_example
OMP_NUM_THREADS=1 RUN_ENV=cloud .venv/bin/python -m src.leakage_test | tail -n 10
OMP_NUM_THREADS=1 RUN_ENV=cloud .venv/bin/python -m src.evaluate_v1 --out results/evaluation_metrics.json --log data/evaluation_log.txt
RUN_ENV=cloud .venv/bin/python scripts/build_reproducibility_manifest.py
/opt/anaconda3/bin/python3 scripts/generate_artifacts.py
OMP_NUM_THREADS=1 RUN_ENV=cloud .venv/bin/python -m unittest discover -s tests -v
(cd report && tectonic final_report.tex)

# Full re-ingest + retrain + 200-call LLM suite (Cloud GPU with vLLM endpoint):
RUN_ENV=cloud LLM_API_BASE=http://<vllm-host>:8000/v1 RUN_INGEST=1 RUN_TRAIN=1 RUN_LLM=1 bash run_all.sh
```

## 4. Seeds, Splits & Statistical Protocol

- Chronological splits (`electronic_spy_28y_1998_2025`): Train `1998-01-21..2017-11-29` (`n=159`), 41-day gap, Dev `2018-01-17..2020-12-02` (`n=24`), 34-day gap, Held-Out Test `2021-01-13..2025-11-26` (`n=40`).
- Contrastive retriever (`DualTrackBiEncoder`): `seed=42`, 18 epochs, `batch_size=24`, `lr=3e-5`, `regime_weight=0.40`, `attn_implementation="eager"`.
- Bootstrap resampling: `10,000` paired event resamples, `seed=42`; Holm–Bonferroni & Benjamini–Hochberg family adjustments; 10 bps (`0.0010`) total round-trip cost per active 5-day position; Sharpe annualized by `sqrt(8)`, `r_f=0`.

## 5. Known Reproducibility Limitations

1. Live GCP Vertex AI GPU execution was not performed locally (`gcloud` unavailable); container build & live cloud billing remain unverified until submitted to an active GCP project.
2. Saved legacy 4-year `Llama 3` predictions (`results/llm_predictions.csv`) did not record the Ollama binary digest and used single-rater 0–2 scores (disclosed in Appendix B–C and `audit_report.md`).
3. Upstream `federalreserve.gov` archive HTML/PDFs and `yfinance` adjusted prices may evolve; verify against `reproducibility_manifest_cloud.json` SHA-256 hashes if re-ingesting.
