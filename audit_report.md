# Comprehensive Engineering, Data-Provenance & Scientific Audit Report (`GreenBook-FinRAG`)

Date: 2026-12-19
Scope: End-to-end Google Cloud migration, versioned `v1.0.1` data dictionary and cleaning rebuild, Part C label-free null/underpowered audit and 50-year coverage expansion (`4y → 20y → 28y`), full 28-year experiment suite (FinBERT event study, 183-cycle Information-Gap, `DualTrackBiEncoder` retrieval, supervised dual-track classifiers, 200 controlled `Qwen2.5-7B` calls), and official 6-page ACL report + submission package.

---

## 1. Part C Null / Underpowered Audit Log (Strictly Label-Free)

Triggered by the underpowered null result in the initial 4-year `Llama 3` study (`2022–2025`, held-out `n=16`, only 2 Down, Sharpe SE `0.707`, 80%-power MDE `1.98`), every check below was conducted **strictly label-free** (zero held-out `2021–2025` test labels inspected during cleaning, extraction, or coverage-window selection):

| Audit Check | Label-Free? | Empirical Finding | Remediation & Versioned Fix (`v1.0.1`) |
| :--- | :---: | :--- | :--- |
| **C.1 Official raw URLs & dates** | Yes | On `1998–2002`, Fed Beige Book PDFs use dual-date filenames `fomc{MEETING_YYYYMMDD}beige{RELEASE_YYYYMMDD}.pdf`. Naive first-date regex grabbed the FOMC meeting date (14 days late!) on **40/40** rows (`1998–2002`). Zero mismatches in `2006–2025`. | Updated `discover_catalog_28y()` in `src/data_cleaning.py` to match explicit `beigeYYYYMMDD` / HTML release dates and prefer last date when multiple appear. Re-verified `0/223` mismatches. |
| **C.2 Legacy HTML body quality** | Yes | `1998–2002` Beige Book HTML pages contain unclosed `<p>` tags, causing `html.parser` to nest paragraphs inside each other (`p[0]` contained `11,250` chars + `"Skip to content"`, triggering boilerplate rejection or massive duplication). | Added `_own_paragraph_text()` in `src/data_cleaning.py` reading only non-`<p>` direct children when nested `<p>` tags exist. Verified `0/223` nav/footer boilerplate hits and min length `3,632` chars. |
| **C.2 Stratified 5-era PDF audit** | Yes | Spot check across all 5 coverage eras (`1993–2025`) caught vertical right-margin tab glyphs (`"o l t u O ... & l e v e D"`) at `x0 = 568pt` leaking into **80/85** `2010–2020` Tealbook A extractions even after 48pt cropping. | Tightened right-margin crop to `min(w - 55, w * 0.91)` (`556.9pt` on 612pt pages) + `upright` character filter (`CLEANING_VERSION = "v1.0.1"`). Verified **`0/447`** remaining tab artifacts, **`0/447`** mid-sentence truncations, **`0/447`** short docs `<1,500` chars. |
| **C.3 Date & SPY ticker alignment** | Yes | Verified `SPY` inception `1993-01-29`, `^VIX` from `1990-01-02`, `^IRX` from `1970-01-02`; exact NYSE trading-day `T+1 Open -> T+6 Open` alignment; `9/223` Beige Books exceed `±5%` (2001, 2002, 2011, 2014, Mar/Sep 2020, 2022) — retained unclipped and flagged in `is_return_outlier_5pct`. Verified split gaps: Train→Dev `41 days`, Dev→Test `34 days`. | Loudly validated by `src/validate_data.py` (`PASS`, `0` missing labels, `0` embargo violations, `0` overlapping windows). |
| **C.4 Retrieval corpus & leakage** | Yes | Verified all 447 `doc_id`s unique, `0` dropped duplicates, `v1.0.1` index built strictly from cleaned versioned CSV. Full-corpus leakage diagnostic confirmed ungated search leaks **363/669 (`54.3%`)** slots across 28 years vs. **`0/663 (0.0%)`** strictly time-gated. | Enforced dual-condition gate (`public_release_date < q` AND `outcome_end < q`) in FAISS, BM25, `DualTrackBiEncoder`, and all 200 LLM calls (`assert` on every retrieved doc). |
| **C.5 LLM prompt & output integrity** | Yes (Dev-only) | Initial prompt wording (`"Flat" (most common baseline regime)`) caused 90% Flat collapse and missing `doc_id`s; verified fix strictly on 4 `Dev (2018–2020)` events before running 200 held-out Test calls. Also fixed Layer-3 automated `%` check to recognize prompt-supplied return metadata (`contemp_5d_return`, `hist_return_open_to_open`), dropping false-positive ungrounded `%` from `72.5%` to `0.0%–2.5%`. | Pinned `qwen2.5:7b` GGUF SHA-256 `845dbda0...`, recorded `cleaning_version`, `coverage_window`, `run_env`, `model_digest` in every row of `results/qwen25_predictions.csv` (`0/200` JSON errors). |
| **C.6–C.7 Statistical power & 50-year coverage expansion** | Yes | Probed `1970–2025` upstream archives (`data/COVERAGE_AVAILABILITY.md`): pre-1993 lacks `SPY`; `1970–1995` Beige Books return HTTP 404; `1996` has only 2 releases; `1993–2020` Greenbook/Tealbook A PDFs are 100% digital (zero OCR). Objective stopping rule locked **`electronic_spy_28y_1998_2025`** (`447` docs, Train `159` vs `96` in 20y, Test fixed at `2021–2025 n=40`, MDE tightened `1.98 -> 1.25`). | Frozen prior to held-out Test scoring; reported **4y, 20y, and 28y side-by-side** (Table 2 of report). Expansion exposed that the 20y supervised GB-RAG gain (`0.500 vs 0.400`) was sample-fragile (reversing to `0.325 vs 0.550` on 28y) while proving `DualTrack-FT` retrieval strengthens robustly (`P@3 0.408 -> 0.542`). |

---

## 2. Cloud Migration & Codebase Hygiene Summary

- **Google Cloud Infrastructure (`cloud/`):** Created `Dockerfile`, `requirements-cloud.txt`, `gcs_paths.yaml`, `setup_gcp.sh`, `submit_training.sh`, and `budget_guard.md` targeting Vertex AI Custom Training (Spot NVIDIA L4/T4) with GCE Deep Learning VM fallback.
- **Unified Runtime Resolver (`src/runtime.py`):** Removed all hardcoded `torch.device("mps")` calls from `src/event_study.py`, `src/retrieval_train.py`, `src/forecast_models.py`, `src/llm_experiments.py`, `src/rag_pipeline.py`, and `src/baselines.py`. Under `RUN_ENV=cloud`, device strictly resolves `cuda -> cpu` (never MPS) and LLM calls route to OpenAI-compatible vLLM/Vertex endpoints (never local Ollama).
- **Transparent Cloud Cost Disclosure:** Live GCP Vertex AI submission was not executed because `gcloud` CLI was not provisioned in this environment. **Estimated Spot GCP cost:** `$0.48` per full 28y run (`budget_guard.md`). **Actual GCP billed cost:** `$0.00` (all empirical runs executed reproducibly under `RUN_ENV=local` on Apple M1 Max; all cloud-mode code paths and `21/21` unit tests verified under `RUN_ENV=cloud`).
- **Author Roster Consistency:** Confirmed zero remaining `"Charles"` labels across code, report, and documentation (`Matthew Cheng (Cheng Kam Fung)`, `Cyril Cheng (Cheng Tsz Yiu)`, `Huahui Wu`).

---

## 3. Remaining Blocking TODOs & Risks

1. **Video presentation link (`VIDEO_LINK_PLACEHOLDER`):** Replace placeholder in `report/final_report.tex` (title block + Appendix Table 7) and `README.md` once slides and video recording are finalized, then recompile `report/final_report.pdf`.
2. **GitHub repository visibility:** `https://github.com/matthewkfc/GreenBook-FinRAG` is currently private (`isPrivate: true`); make it public or grant TA/instructor access before submission.
3. **Live GCP Vertex AI submission & measured cloud billing:** Run `GCP_PROJECT_ID=<id> bash cloud/setup_gcp.sh && bash cloud/submit_training.sh` in a provisioned GCP project if live cloud billing logs and container image digests are desired.
4. **Optional dual-rater human faithfulness study:** Legacy 4y human scores (`1.84 vs 1.19`) reflect one rater; the 200 `Qwen2.5-7B` calls use automated 3-layer checks + qualitative inspection. Running two independent human annotators with Appendix C's strict 0–2 rubric would yield Cohen's $\kappa$.
