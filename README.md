# GreenBook-FinRAG

Time-Gated Retrieval-Augmented Generation (RAG), Contrastive Dual-Track Retrieval, and 12-District + Board-of-Governors Multi-Document NLP across 28–29 years of official Federal Reserve archives (**Greenbook / Tealbook A PDFs** under strict 5-calendar-year public-release embargo, **Beige Book National Summaries & 12 Regional District Reports**, and **FOMC Policy Statements & Minutes**) evaluated on 5-trading-day forward **SPY** direction and post-cost net Sharpe.

- **Official 6-Page ACL Report (+ Ack/Refs + 2-Page Appendix):** [`report/final_report.pdf`](report/final_report.pdf) (source: [`report/final_report.tex`](report/final_report.tex))
- **Public Repository:** <https://github.com/matthewkfc/GreenBook-FinRAG>
- **Video Presentation:** `VIDEO_LINK_PLACEHOLDER` *(local narrated deck + presenter video generated at `presentation/GreenBook_FinRAG_Presentation.mp4`; upload URL pending in [`submission_checklist.md`](submission_checklist.md))*
- **Pre-Registered `v2.0` Protocol:** [`docs/PREREGISTERED_DISTRICT_PROTOCOL.md`](docs/PREREGISTERED_DISTRICT_PROTOCOL.md)
- **Data Dictionary & Quality Report (`v1.0.1`):** [`data/data_dictionary.yaml`](data/data_dictionary.yaml) | [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md) | [`data/DATA_QUALITY_REPORT.md`](data/DATA_QUALITY_REPORT.md) | [`data/COVERAGE_AVAILABILITY.md`](data/COVERAGE_AVAILABILITY.md)
- **Cloud Architecture, Audits & Manifests:** [`cloud/`](cloud/) | [`reproducibility_manifest_cloud.json`](reproducibility_manifest_cloud.json) | [`audit_report.md`](audit_report.md) | [`scripts/audit_report_numbers.py`](scripts/audit_report_numbers.py)

---

## Core Scientific Findings (28y `v1.0.1` + 29y `v2.0` Extension, 1998–2026)

Triggered by an underpowered null in our initial 4-year `Llama 3` baseline (`2022–2025`, `n=16` held-out test Beige Books, 2 Down; FinRAG minus No-RAG Acc `-0.062, p=0.816`, Sharpe `-0.149, p=0.632`), we executed a **label-free data-provenance audit and coverage expansion (`4y → 20y → 28y`)**, freezing `447` official Federal Reserve documents (`224` Greenbook/Tealbook A `1993–2020`, `223` Beige Books `1998–2025`; Train `1998–2017 n=159`, 41d gap, Dev `2018–2020 n=24`, 34d gap, Held-Out Test `2021–2025 n=40`). We explicitly disclose post-null expansion and second-stage test reuse, report 4y/20y/28y side by side, and add a **pre-registered `v2.0` extension** (`2,770/2,772` 12-district Beige Book reports + `471` Board of Governors FOMC Statements/Minutes with verified Minutes lag `[19d, 58d]` + `8` **100% pristine zero-reuse `2026` Beige Books**).

1. **Primary Directional/Trading Null for 5-Year Embargoed Greenbooks:** Across 200 controlled `Qwen2.5-7B` calls (`5 × 40`, pinned GGUF SHA-256 `845dbda0...`, `0/200` invalid JSON; proposal deviation from unpinned `Llama 3` explicitly documented), five-year-embargoed Greenbook RAG yields **no statistically significant evidence of improvement** over No-RAG: `GreenBook-RAG (DualTrack-FT)` scores Acc `0.250 [0.125, 0.400]`, Macro-F1 `0.226 [0.106, 0.351]`, and Net Sharpe `-0.546 [-1.362, +0.365]` vs. No-RAG `0.275 / 0.263 / -0.520` (paired Acc `-0.025 [-0.125, +0.075], p=0.751`; Macro-F1 `-0.037, p=0.735`; Sharpe `-0.026, p=0.553`; all Holm `p_H = 1.000`). At `n=40` (`Sharpe SE=0.447`, MDE `1.25`), this null does not certify equivalence.
2. **Contrastive Retrieval Gains (Strictly Frozen Benchmark 1B):** Fine-tuning `DualTrackBiEncoder` strictly on Train (`1998–2017`, `159` cycles) and Dev Benchmark 1A (`2018–2020`, `n=24`, pool `224`) triples FOMC alignment (`MRR 0.256`, `Hybrid RRF 0.284` vs. Frozen `0.081`, `p < 0.009`; `R@10 0.667`). On **strictly frozen** Benchmark 1B (`2021–2025, n=40`, zero model/hyperparam selection), `DualTrack-FT (GB)` achieves **`P@3 0.542, nDCG@3 0.544`** vs. Frozen `0.375` (`p=0.0026`) and BM25 `0.383` (`p=0.0096`).
3. **Descriptive HAC Event Study & Secondary Borderline Source-Swap:** Hardening our descriptive/exploratory `N=223` event study with **Newey–West HAC (`lag=4`)** and moving-block bootstrap (`block=4`) confirms Beige Book tone reflects already-public VIX (`r=-0.500`, `p_HAC=3.7×10^-4`, block CI `[-0.639, -0.303]`) and `90d ΔIRX` (`r=+0.584`, `p_HAC=1.1×10^-8`), while Greenbook–VIX (`r=-0.221`) weakens to non-significance under HAC (`p_HAC=0.095`) and 5d drift is null (`r=+0.066`). Greenbooks descriptively use `2.3×` less hedging (`0.28%` vs. `0.64%`, `p_HAC=2.5×10^-15`). Secondary Source-Swap `BeigeBook-RAG` achieves a **borderline** Macro-F1 lift (`+0.162 [+0.023, +0.303]`, `p=0.012`, `p_BH=0.049`, **Holm non-significant `p_H=0.096`**) with negative Net Sharpe (`-0.002` vs. Always Up `+0.169`).
4. **Zero-Leakage Slot Accounting & Decoupled Rationale Audits:** Dual temporal gating removes **`54.3%`** (`363/669`) ungated leakage (**`0/663`** gated; exact 6-slot accounting for early-1998 embargo shortages on `BB_1998_01_21` [0], `BB_1998_03_18` [1], and `BB_1998_05_06` [2]) and lifts L1 retrieved-ID traceability to **`95.0%–97.5%`** (`0.0%` future dates; structural `0%` for No-RAG; traceability $\neq$ semantic faithfulness; legacy 4y human score used a single rater with no $\kappa$).
5. **Pre-Registered `v2.0` 12-District + Board-of-Governors + Pristine 2026 Extension:** Pre-test Ridge weights (`1998–2020`, `n=183`) show financial/tech hubs (**Boston `+13.7`**, **New York `+9.8`**, **San Francisco `+8.5`** bps/SD) carry positive equity alignment vs. Philadelphia (`-10.1`) and Chicago (`-7.3`). Adding 12-district + Board-of-Governors + time-gated RAG lifts 16-year pre-test walk-forward Sharpe monotonically (`-0.149 → -0.018 → +0.069 → +0.306`, `n=128`, beating Reversal `p_H=0.025`). Frozen out-of-sample evaluation honestly exposes regime fragility on `2021–2025` (`-0.154`, `p_H=1.000`), while on the **100% pristine `2026` down-market holdout (`n=8`, Always Up `-1.494`)**, `A3 +BoG (+0.049)` and `Secondary LogReg (+0.069, Acc 0.500)` preserve capital (wide `n=8` CIs spanning zero; pooled `2021–2026` `p_H=1.000`).

---

## Reproducing From GitHub Clone (External Reviewers)

Because raw Federal Reserve PDFs/HTML and market CSVs are git-ignored per course guidelines, run **`scripts/fetch_corpus.py`** once after cloning to re-download, clean, validate, and verify SHA-256 hashes against [`reproducibility_manifest_cloud.json`](reproducibility_manifest_cloud.json):

```bash
# 0. Re-download & validate official Federal Reserve + market corpora (v1.0.1 + v2.0) and check SHA-256:
python scripts/fetch_corpus.py                 # full v1.0.1 + v2.0 (or --v1-only / --verify-only)

# 1. Cloud-safe deterministic reproduction, 5 figures, 22 unit tests, PDF compile & 265-cell numeric audit:
RUN_ENV=cloud bash run_all.sh

# 2. Google Cloud Vertex AI deployment (requires gcloud CLI & provisioned GCP project):
GCP_PROJECT_ID=<your-project> bash cloud/setup_gcp.sh
GCP_PROJECT_ID=<your-project> bash cloud/submit_training.sh

# 3. Local-only full retrain + Qwen2.5-7B re-execution (requires local ollama serve):
RUN_ENV=local RUN_TRAIN=1 RUN_LLM=1 bash run_all.sh
```

---

## Team Module Ownership & Author Contributions

| Module | Owner | Responsibility |
| :--- | :--- | :--- |
| `src/data_cleaning.py`, `src/validate_data.py`, `src/district_and_fomc_ingest.py`, `scripts/fetch_corpus.py`, `src/runtime.py`, `src/rag_pipeline.py`, `src/retrieval_train.py`, `src/leakage_test.py`, `src/auditable_example.py`, `cloud/*` | **Matthew Cheng** (Cheng Kam Fung) | 50-year provenance audit, `v1.0.1` + `v2.0` (12-district & FOMC Board) ingestion/cleaning, GCP Vertex AI migration (`RUN_ENV=cloud\|local`), `DualTrackBiEncoder` training, leakage slot accounting (`0/663` vs. `363/669`), and `2024-01-17` audit |
| `src/baselines.py`, `src/event_study.py`, `src/forecast_models.py`, `src/district_nlp_models.py`, `src/evaluate.py`, `src/evaluate_v1.py`, `scripts/audit_report_numbers.py` | **Huahui Wu** | Non-LLM, supervised, and `v2.0` 12-district models, HAC/block-bootstrap event study & Info-Gap analysis, paired bootstrap with Holm/BH adjustments, 265-assertion full-report numeric auditor, and three-layer rationale audits |
| `src/llm_prompting.py`, `src/llm_experiments.py`, `src/llm_district_experiment.py`, `app.py` | **Cyril Cheng** (Cheng Tsz Yiu) | Controlled `Qwen2.5-7B` (`200` v1 + `56` v2 calls) & legacy `Llama 3` JSON inference, Gradio UI, and initial single-rater rationale annotations |
