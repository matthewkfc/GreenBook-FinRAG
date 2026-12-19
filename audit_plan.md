# Audit Plan & Execution Roadmap (`GreenBook-FinRAG` Cloud Migration, Data Rebuild & Coverage Expansion)

Date: 2026-12-19
Freeze Policy: All data-dictionary rules, cleaning logic, coverage-window decisions, and split boundaries are decided **strictly label-free** prior to touching the held-out `2021–2025` test labels.

---

## 1. Step 0 Repository Inventory & Hardcoded Local-Backend Audit

| Path | Purpose | Compute Backend (Before) | Apple / MPS / Ollama Refs | Data-Dict / Cleaning / Window Issues | Edit Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `src/runtime.py` | *(missing)* Unified device/env resolver | None | None | No `RUN_ENV=cloud` vs `local` abstraction | **Create** (`cuda -> cpu` in cloud; optional `mps`/Ollama strictly behind `RUN_ENV=local`) |
| `cloud/*` | *(missing)* GCP Vertex AI / GCE infra | None | None | No Dockerfile, GCS paths, setup/submit scripts, budget guard | **Create** (`Dockerfile`, `requirements-cloud.txt`, `setup_gcp.sh`, `submit_training.sh`, `gcs_paths.yaml`, `budget_guard.md`) |
| `src/data_ingestion.py` | Live Fed PDF/HTML + SPY scraper | CPU | None | Hardcoded `2000–2020` / `2006–2025`; lacked raw file SHA-256, fetch timestamp, extraction method, coverage_era, versioned `data/raw/` & `data/processed/v1/` | **Refactor** to raw-archive ingestor feeding `src/data_cleaning.py` (supports `1992–2020` GB + `1997–2025` BB) |
| `src/data_cleaning.py` | *(missing)* Versioned staged cleaning pipeline | None | None | Cleaning mixed into ingestion; no NFKC, dedup on `(source, meeting_date, text_sha256)`, outlier report, or freeze hash | **Create** (`cleaning_version = v1.0.0`, staged raw $\rightarrow$ interim $\rightarrow$ `data/processed/v1/`) |
| `src/validate_data.py` | *(missing)* Loud schema/leakage validator | None | None | Inline checks only; no coverage_era / split-overlap / SPY alignment / duplicate checks | **Create** (fails loudly on all 8 contract invariants) |
| `data/data_dictionary.yaml`, `data/DATA_DICTIONARY.md` | *(missing)* Formal versioned data dictionary | None | None | No formal schema specification | **Create** from scratch |
| `data/COVERAGE_AVAILABILITY.md`, `data/DATA_QUALITY_REPORT.md` | *(missing)* 50-yr reconnaissance & quality report | None | None | No era-by-era provenance audit | **Create** |
| `src/event_study.py` | FinBERT scoring, event study, info-gap | Hardcoded `mps` first | `torch.backends.mps.is_available()` | Needs `resolve_device()`, versioned `data/processed/v1/` input, 29-year `1997–2025` splits | **Update** |
| `src/retrieval_train.py` | DualTrackBiEncoder training + Recall@k/MRR | Hardcoded `mps` first | `torch.backends.mps.is_available()` | Needs `resolve_device()`, versioned `v1` corpus, `1997–2017` Train / `2018–2020` Dev / `2021–2025` Test | **Update** |
| `src/forecast_models.py` | Supervised dual-track & non-LLM baselines | Hardcoded `mps` first | `torch.backends.mps.is_available()` | Needs `resolve_device()`, versioned `v1` corpus, side-by-side 20y vs 29y tracking | **Update** |
| `src/llm_experiments.py` | 5-condition controlled Qwen2.5-7B RAG suite | Hardcoded `mps` + Ollama | `ollama.chat`, `mps` | Needs cloud OpenAI-compatible vLLM endpoint (`RUN_ENV=cloud`) + `RUN_ENV=local` Ollama fallback, revised balanced prompt + strict grounding | **Update** |
| `src/llm_prompting.py`, `app.py` | Single-query LLM helper & Gradio UI | Ollama | `ollama` | Mark local Ollama strictly `RUN_ENV=local` | **Update** |
| `src/evaluate.py` | Primary statistical & trading evaluator | CPU | None | Add unified master evaluation of ALL 29-year baselines + supervised + 5 LLM conditions + Holm/BH + 3-layer rationale audit + original/20y/29y side-by-side comparison | **Update** |
| `src/leakage_test.py`, `src/auditable_example.py` | Leakage diagnostic & 2024-01-17 audit | CPU | None | Point to versioned `data/processed/v1/processed_dataset.csv` | **Update** |
| `run_all.sh`, `Makefile` | End-to-end runner | Local `.venv` only | Local Anaconda/Ollama paths | Make `RUN_ENV=cloud` vs `RUN_ENV=local` aware, integrate cleaning/validation/tests/figures/PDF | **Update** |
| `tests/test_data_cleaning.py`, `tests/test_pipeline.py` | Automated test suite | CPU | None | Add dedicated cleaning/schema/coverage/dedup tests + update pipeline tests for `v1` | **Create / Update** |
| `scripts/generate_artifacts.py`, `scripts/build_reproducibility_manifest.py` | Figures + manifests | Local | Local paths | Add 4 publication figures (timeline, held-out CI, retrieval Recall@k/MRR, event-study/info-gap) + `reproducibility_manifest_cloud.json` | **Update** |
| `report/final_report.tex`, `report/final_report.pdf` | Official ACL 6-page paper + 2-page Appendix | Local `tectonic` | Local CPU mentions | Rewrite for GCP architecture, data dictionary v1, 29-year coverage expansion (with 4y/20y/29y comparison), event study, retrieval training, supervised & Qwen2.5-7B results, null audit | **Rewrite & Recompile** |

---

## 2. Step-by-Step Execution TODO List

1. **Part C.7 Reconnaissance (`data/COVERAGE_AVAILABILITY.md`):** Document 1970–2025 availability across Federal Reserve archives and `yfinance`; lock the **29-year Electronic Era (`1997–2025` Beige Books, `1992–2020` Greenbooks)** using strictly label-free availability/quality/power criteria.
2. **Part A Cloud Migration (`cloud/`, `src/runtime.py`, `run_all.sh`):** Build containerized GCP Vertex AI / GCE NVIDIA L4 (fallback T4) migration layer, GCS URI manifest, budget guard, `RUN_ENV=cloud|local` device resolver (`cuda -> cpu` in cloud; zero hardcoded `mps` in cloud paths), and `reproducibility_manifest_cloud.json` (honestly noting live GCP execution status since `gcloud` is not installed locally).
3. **Part B Data Dictionary & Cleaning v1 (`data/data_dictionary.yaml`, `data/DATA_DICTIONARY.md`, `src/data_cleaning.py`, `src/validate_data.py`, `tests/test_data_cleaning.py`):** Ingest raw 1992–2025 Fed archive into `data/raw/` with SHA-256 & fetch timestamps, run versioned NFKC/boilerplate/date/dedup/outlier cleaning into `data/processed/v1/` (preserving prior `data/processed_dataset.csv` untouched!), validate loudly, and generate `data/DATA_QUALITY_REPORT.md`.
4. **Part D Re-Run Complete Experiment Suite (on frozen `v1` 29-year corpus, `Train 1997–2017`, `Dev 2018–2020`, `Held-Out Test 2021–2025 n=40`):**
   - FinBERT scoring + 29-year Beige Book Event Study + ~192-cycle Information-Gap Analysis
   - `DualTrackBiEncoder` contrastive training + Benchmark 1A (FOMC alignment Recall@k/MRR) + Benchmark 1B (Time-gated macro-regime retrieval + Source-Swap paired bootstrap)
   - `forecast_models.py` supervised dual-track classifiers & non-LLM baselines
   - 200 controlled `Qwen2.5-7B` calls across all 5 retrieval conditions on the 40 held-out 2021–2025 Beige Books
   - Full-corpus Leakage Diagnostic (`0` gated vs. ungated leaks)
   - Unified statistical evaluation (`results/evaluation_metrics.json`) with paired 95% CIs, Holm–Bonferroni & BH adjustments, 3-layer rationale audit, power/MDE, and side-by-side 4y / 20y / 29y window comparison.
5. **Part E Figures, ACL Report, Docs & GitHub Sync:** Regenerate 4 publication figures, rewrite 6-page ACL paper + Acknowledgements/References + 2-page Appendix, pass all automated tests and validation checks (`RUN_ENV=cloud` test pass + `RUN_ENV=local` execution), update `README.md`, `REPRODUCIBILITY.md`, `audit_report.md`, `submission_checklist.md`, and push cleanly to GitHub.
