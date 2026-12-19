# Google Cloud Architecture & Budget Guard (`GreenBook-FinRAG`)

## 1. Backend Selection & Rationale

| Tier | Google Cloud Backend | Compute Spec | VRAM | Why Selected |
| :--- | :--- | :--- | :---: | :--- |
| **Primary** | **Vertex AI Custom Training Job** (containerized) | `g2-standard-8` + 1× **NVIDIA L4** (Spot / Preemptible) | 24 GB | Reproducible immutable container digest, automatic VM teardown upon job completion (zero idle billing), and 24 GB VRAM easily hosts `Qwen2.5-7B-Instruct` (4-bit/FP8 vLLM) + `ProsusAI/finbert` + `DualTrackBiEncoder` training in one pipeline. |
| **Fallback** | **GCE GPU VM / Vertex AI T4** | `n1-standard-8` + 1× **NVIDIA T4** (Spot / Preemptible) | 16 GB | Broadest regional quota availability for academic GCP credits; sufficient for `ProsusAI/finbert`, `DualTrackBiEncoder`, and quantized `Qwen2.5-7B` (`AWQ`/`GGUF`). |
| **Local Dev Only** | Local workstation (`RUN_ENV=local`) | Local accelerator + local Ollama | — | Strictly gated behind `RUN_ENV=local` for offline debugging and local verification when `gcloud` is unavailable. Never referenced in submitted cloud execution paths. |

## 2. Estimated vs. Actual Cloud Cost (Transparent Accounting)

> **Important Honesty Disclosure:** `gcloud` CLI is not installed/authenticated in the current execution environment, so **no live GCP Vertex AI job has been billed or executed yet**. Table entries below strictly separate **estimated** GCP rates (us-central1 list prices as reference) from **actual** billed spend (`\$0.00 / NOT_YET_EXECUTED_ON_GCP`, tracked as a blocking TODO in `submission_checklist.md`).

| Pipeline Stage | Est. L4 Runtime | Est. L4 Spot Cost (\~\$0.35/hr) | Est. L4 On-Demand (\~\$0.85/hr) | Actual GCP Spend |
| :--- | :---: | :---: | :---: | :---: |
| Corpus ingest + cleaning `v1` (CPU/GCS sync) | 3 min | \$0.02 | \$0.04 | **\$0.00 (not executed on GCP)** |
| FinBERT scoring (447 Fed docs) | 1 min | \$0.01 | \$0.01 | **\$0.00 (not executed on GCP)** |
| `DualTrackBiEncoder` training + retrieval eval | 1 min | \$0.01 | \$0.01 | **\$0.00 (not executed on GCP)** |
| Supervised forecasting + leakage + tests | 1 min | \$0.01 | \$0.01 | **\$0.00 (not executed on GCP)** |
| 200 controlled `Qwen2.5-7B` calls (vLLM L4) | 6 min | \$0.04 | \$0.09 | **\$0.00 (not executed on GCP)** |
| GCS storage (< 500 MB) + Artifact Registry (< 5 GB) | monthly | \$0.05 | \$0.05 | **\$0.00 (not executed on GCP)** |
| **Total per full pipeline run** | **~12 min** | **~\$0.14 (est.)** | **~\$0.21 (est.)** | **\$0.00 (pending GCP run)** |

## 3. Hard Budget Guardrails

1. **Vertex AI auto-termination:** Custom Training Jobs automatically release the GPU immediately upon exit (no forgotten running notebook VMs).
2. **Hard job timeout:** Configure `scheduling.timeout = 3600s` (1 hour max; worst-case single-job exposure < \$1.00 on-demand).
3. **Billing budget alerts:** Set Cloud Billing Budget alerts at **\$5 (50%)**, **\$10 (100%)**, and **\$20 (hard stop / PubSub quota disable)**.
4. **Single corpus ingest to GCS:** Download the Federal Reserve archive once to `gs://${GCS_BUCKET}/greenbook-finrag/v1/raw/` and reuse deterministically across reruns (`RUN_INGEST=0`).
5. **Secrets hygiene:** Store `HF_TOKEN` and `LLM_API_KEY` exclusively in **Google Secret Manager**; never commit `.env` or JSON keys to Git.
