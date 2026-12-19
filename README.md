# GreenBook-FinRAG

Time-Gated Retrieval-Augmented Generation (RAG), Contrastive Dual-Track Retrieval, 12-District + Board-of-Governors Multi-Document NLP, and **Bayes-Calibrated Shadow Greenbook (`v4.0`, Greenbook-as-Training Privileged Teacher / LUPI)** across 29 years of official Federal Reserve and Federal Reserve Bank of Philadelphia archives (**224 Greenbook / Tealbook A PDFs** + **183 official Philadelphia Fed numerical Greenbooks**, **231 Beige Book National Summaries + 2,770 12-District Regional Reports**, and **471 Board of Governors FOMC Policy Statements & Minutes**).

- **Official 6-Page ACL Report (+ p.7 Ack/Refs + 2-Page Appendix = 9pp total; 7 Figures, 11 Tables; `353/353` Audit Passed):** [`report/final_report.pdf`](report/final_report.pdf) (source: [`report/final_report.tex`](report/final_report.tex))
- **Public Repository (Verified PUBLIC):** <https://github.com/matthewkfc/GreenBook-FinRAG>
- **15-Slide Widescreen PowerPoint Deck & TED-Talk Script:** [`presentation/GreenBook_FinRAG_Presentation.pptx`](presentation/GreenBook_FinRAG_Presentation.pptx) | [`presentation/TED_TALK_SCRIPT.md`](presentation/TED_TALK_SCRIPT.md) *(15 data-rich slides, all 7 figures, speaker notes & fast/slow TED-Talk pacing cues)*
- **Video Presentation (TED-Talk Neural Voice + Slides):** <https://drive.google.com/drive/folders/1mZEBH5huXNV2Byf_ruH3XNjfdvUiezVS?usp=sharing> *(1080p narrated slide + presenter video voiced with `en-US-AndrewMultilingualNeural`; raw local `.mp4` & personal portrait photo stay git-ignored)*
- **Pre-Registered `v2.0` Protocol:** [`docs/PREREGISTERED_DISTRICT_PROTOCOL.md`](docs/PREREGISTERED_DISTRICT_PROTOCOL.md)
- **Data Dictionary & Quality Report:** [`data/data_dictionary.yaml`](data/data_dictionary.yaml) | [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md) | [`data/DATA_QUALITY_REPORT.md`](data/DATA_QUALITY_REPORT.md) | [`data/COVERAGE_AVAILABILITY.md`](data/COVERAGE_AVAILABILITY.md)
- **Cloud Portability Blueprint, Audits & Manifests:** [`cloud/`](cloud/) | [`reproducibility_manifest_cloud.json`](reproducibility_manifest_cloud.json) | [`audit_report.md`](audit_report.md) | [`scripts/audit_report_numbers.py`](scripts/audit_report_numbers.py)

---

## Core Scientific Findings (`v1.0.1` + `v2.0` + `v4.0`, 1998–2026)

1. **Primary Inference-Time Greenbook-RAG Null on 5-Day `SPY` (`v1.0.1`, Held-Out `2021–2025`, `n=40`):** Across 200 controlled `Qwen2.5-7B` calls (pinned GGUF SHA-256 `845dbda0...`, `0/200` invalid JSON; proposal deviation from unpinned `Llama 3` explicitly documented), retrieving five-year-embargoed Greenbooks at inference time yields **no statistically significant evidence of improvement** over No-RAG: `GreenBook-RAG (DualTrack-FT)` scores Acc `0.250 [0.125, 0.400]`, Macro-F1 `0.226 [0.106, 0.351]`, Net Sharpe `-0.546 [-1.362, +0.365]` vs. No-RAG `0.275 / 0.263 / -0.520` (paired Acc `-0.025 [-0.125, +0.075], p=0.751`; Sharpe `-0.026, p=0.553`; Holm `p_H=1.000`; MDE `1.25`). Secondary Source-Swap `BeigeBook-RAG` achieves only a **borderline** Macro-F1 lift (`+0.162`, `p_BH=0.049`, **Holm non-significant `p_H=0.096`**) with negative Net Sharpe (`-0.002` < Always Up `+0.169`).
2. **New Approach — Bayes-Calibrated *Greenbook-as-Training Teacher* (`v4.0 Shadow Greenbook` / LUPI; Post-Hoc/Exploratory Redesign, Zero Held-Out Test-Label Tuning):** Inference-time Greenbook RAG fails because 5-year-embargoed Greenbooks supply stale 5–10-year-old macro regimes (`AUROC 0.391–0.544`). Repurposing strictly embargo-safe historical `(Beige Book_s, Official Philadelphia Fed Greenbook_s)` pairs as a **Bayes-calibrated training-time privileged teacher** (`class_weight=None` + zero-parameter 50/50 late fusion `Blend50`; **`1,544/1,544` strict 5-calendar-year batch-embargo fold assertions passed, `0` violations**) allows a zero-lag student reading only today's 12-district Beige Books + prior public FOMC docs to **decisively beat BOTH stale 5y Greenbook-RAG AND all 12 market signals across 10/10 primary tests after Holm–Bonferroni correction (`p_H <= 0.027`, `p_BH <= 0.017`)**:
   - **Confidential Sustained 2Q Staff Slowdown (`avg gRGDPF0,F1 < 1.5%`, `N=112`):** `ShadowGB Blend50` **AUROC `0.938`** (`Δ=+0.194 [+0.074, +0.335]`, `p_H<0.001`) and `ShadowGB Pure NLP` **AUROC `0.929` / Acc `0.920` / F1 `0.832`** (`p_H=0.017`) vs. Pure Market `0.744` and Stale 5y GB `0.391`.
   - **Confidential Fed Staff Slowdown (`gRGDPF0 < 1.5%`, `N=112`):** `ShadowGB Full` **AUROC `0.906` / Acc `0.920` / Macro-F1 `0.854` / Brier `0.0720`** (`p_H=0.017`) and `ShadowGB Pure NLP` **AUROC `0.895`** (`p_H=0.027`) vs. Pure Market `0.775` (`Brier 0.1088`) and Stale 5y GB `0.544`.
   - **Confidential Fed Staff Labor Deterioration (`UNEMPF0 > UNEMPB1`, `N=120`):** `ShadowGB Pure NLP` **AUROC `0.789` / Acc `0.817` / F1 `0.756` / Brier `0.1471`** (`-35%` Brier error, `p_H=0.014`) vs. Pure Market `0.689 / 0.667 / 0.2254`.
   - **Confidential Industrial Production Contraction (`gIPF0 < 0%`, `N=120`) & Continuous `ΔUNEMP` (`N=112`):** `ShadowGB Blend50` hits **AUROC `0.850` / Acc `0.875` / F1 `0.770`** (`p_H=0.027`); `ShadowGB Pure NLP` hits `ΔUNEMP` **RMSE `0.212`, OOS $R^2 = +0.467$, $r = +0.711$** vs. Pure Market `0.305 / -0.105 / +0.184` (HAC DM `p_H=0.027`; Blend `p_H=0.014`).
   - **Downstream 20-Year Risk Wins vs. Honest Equity Sharpe Boundary (`2006–2025, N=160`):** `ShadowGB Pure NLP` beats Stale 5y GB on High-Vol (`RV > 20%`) **AUROC `0.689` vs `0.496`** (`p_H=0.040`). Parameter-free calibrated overlays (`w_SPY = 1 - P_cal`, 10 bps) cut 20y volatility (**`15.6% → 10.2%–10.4%`**, `p_H<0.001`) and MDD (**`-53.0% → -19.3%`** Pure NLP / **`-20.6%`** `Blend50 SHY+IEF`, `Δ=+32.4pp [+0.6, +38.5]`, `p_BH=0.029`, `p_H=0.074`). **Honest non-significance:** 20y `Blend50` Sharpe (`+0.885` vs `+0.745`, `p=0.179`) & Calmar (`0.436` vs `0.205`) CIs span zero, `2021–2025` Buy-and-Hold (`+1.016`) beats `Blend50` (`+0.901`) due to the 2022–2023 "phantom recession" during an AI rally, and Next-FOMC rates (`Pure Market 87.5%`) confirm rapid market pricing.
3. **Contrastive Retrieval Wins (Strictly Frozen 1B), Exact Leakage Accounting & HAC Event Study:** `DualTrackBiEncoder` triples Dev 1A MRR (`0.256` / Hybrid `0.284` vs. `0.081`, `p<0.009`) and wins strictly frozen Test 1B (`P@3 0.542, nDCG@3 0.544`, `p=0.0026`). Dual gating eliminates `54.3%` (`363/669`) leaks → **`0/663`** gated (exact 6 early-1998 embargo-unfilled slots accounted) and lifts L1 ID traceability to `95.0%–97.5%` (structural `0%` for No-RAG; traceability $\neq$ semantic faithfulness). HAC-hardened descriptive tests (`lag=4`) confirm Beige Book tone mirrors VIX (`r=-0.500, p_HAC=3.7e-4`) and `90d ΔIRX` (`r=+0.584, p_HAC=1.1e-8`) while `GB-vs-VIX` weakens to non-significance (`p_HAC=0.095`).
4. **Pre-Registered `v2.0` 12-District + BoG + Pristine `2026` Holdout:** Pre-test Ridge weights (`1998–2020`, `n=183`) show Boston (`+13.7`), NY (`+9.8`), and SF (`+8.5`) lead vs. Philadelphia (`-10.1`) and Chicago (`-7.3`), lifting 16y pre-test WF Sharpe monotonically (`-0.149 → +0.306`, `n=128`), while `2021–2025` (`-0.154`) and pooled `2021–2026` (`n=48`) remain null (`p_H=1.000`; pristine `2026 n=8` is directional down-market regime sensitivity only).

---

## Reproducing From a Fresh GitHub Clone (External Reviewers)

> **Important:** Raw Federal Reserve PDFs/HTML, Philadelphia Fed spreadsheets, and processed market CSVs are git-ignored per course guidelines. After cloning, **run `python scripts/fetch_corpus.py` first** before running `run_all.sh`.
> **Cloud Compute Disclosure:** All Google Cloud Vertex AI blueprints (`cloud/`, `RUN_ENV=cloud` `cuda→cpu` + vLLM parity) are verified under `RUN_ENV=cloud`, **but live GCP was not executed (`$0.00` actual GCP spend; estimated Spot cost `$0.48`/run)**. All reported empirical results were produced reproducibly on local Apple M1 Max hardware (`RUN_ENV=local`).

```bash
# Step 0 (Required after fresh clone): Re-download & validate official Federal Reserve + Philadelphia Fed + market corpora
python scripts/fetch_corpus.py                 # fetches v1.0.1 + v2.0 + v3.0 Philly Fed GBs & checks SHA-256

# Step 1: Run v4.0 Bayes-Calibrated Shadow Greenbook (LUPI, 1,544 embargo fold checks)
python -m src.shadow_greenbook

# Step 2: Cloud-portable verification, 7 figures, 23 unit tests, ACL PDF compile & 353-cell numeric audit
RUN_ENV=cloud bash run_all.sh

# Optional: Submit containerized job to Google Cloud Vertex AI (requires provisioned GCP project & gcloud CLI)
GCP_PROJECT_ID=<your-project> bash cloud/setup_gcp.sh
GCP_PROJECT_ID=<your-project> bash cloud/submit_training.sh

# Optional: Local-only full retrain + Qwen2.5-7B re-execution (requires local ollama serve)
RUN_ENV=local RUN_TRAIN=1 RUN_LLM=1 bash run_all.sh
```

---

## Team Module Ownership & Author Contributions

| Module | Owner | Responsibility |
| :--- | :--- | :--- |
| `src/data_cleaning.py`, `src/validate_data.py`, `src/district_and_fomc_ingest.py`, `src/shadow_greenbook.py`, `scripts/fetch_corpus.py`, `src/runtime.py`, `src/rag_pipeline.py`, `src/retrieval_train.py`, `src/leakage_test.py`, `src/auditable_example.py`, `cloud/*` | **Matthew Cheng** (Cheng Kam Fung) | 50-year provenance audit, `v1.0.1`–`v3.0` (Fed, 12-district, FOMC & Philadelphia Fed) ingestion/cleaning, cloud-portable GCP blueprints, `DualTrackBiEncoder`, `v3.0` Shadow Greenbook LUPI, leakage slot accounting (`0/663` vs. `363/669`), and `2024-01-17` audit |
| `src/baselines.py`, `src/event_study.py`, `src/forecast_models.py`, `src/district_nlp_models.py`, `src/evaluate.py`, `src/evaluate_v1.py`, `scripts/audit_report_numbers.py` | **Huahui Wu** | Non-LLM, supervised, and `v2.0` 12-district models, HAC/block-bootstrap event study & Diebold–Mariano tests, paired bootstrap with Holm/BH adjustments, 330+-assertion full-report numeric auditor, and three-layer rationale audits |
| `src/llm_prompting.py`, `src/llm_experiments.py`, `src/llm_district_experiment.py`, `app.py` | **Cyril Cheng** (Cheng Tsz Yiu) | Controlled `Qwen2.5-7B` (`200` v1 + `56` v2 calls) & legacy `Llama 3` JSON inference, Gradio UI, and initial single-rater rationale annotations |
