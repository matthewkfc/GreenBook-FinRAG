# GreenBook-FinRAG

Time-Gated Retrieval-Augmented Generation (RAG) & Contrastive Dual-Track Retrieval using 28 years of official Federal Reserve **Greenbook / Tealbook A PDFs** (subject to a strict 5-calendar-year public-release embargo) and **Beige Books** to interpret Federal Reserve communications and forecast 5-trading-day forward **SPY** direction.

- **Official 6-Page ACL Report (+ Ack/Refs + 2-Page Appendix):** [`report/final_report.pdf`](report/final_report.pdf) (source: [`report/final_report.tex`](report/final_report.tex))
- **Repository:** <https://github.com/matthewkfc/GreenBook-FinRAG>
- **Video Presentation:** `VIDEO_LINK_PLACEHOLDER` *(blocking TODO in [`submission_checklist.md`](submission_checklist.md) pending slide finalization and recording)*
- **Data Dictionary & Quality Report (`v1.0.1`):** [`data/data_dictionary.yaml`](data/data_dictionary.yaml) | [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md) | [`data/DATA_QUALITY_REPORT.md`](data/DATA_QUALITY_REPORT.md) | [`data/COVERAGE_AVAILABILITY.md`](data/COVERAGE_AVAILABILITY.md)
- **Cloud Architecture & Manifest:** [`cloud/`](cloud/) | [`reproducibility_manifest_cloud.json`](reproducibility_manifest_cloud.json) | [`audit_report.md`](audit_report.md)

---

## Core Scientific Findings (Frozen 28-Year `v1.0.1` Corpus, 1998–2025)

Triggered by an underpowered null in our initial 4-year `Llama 3` baseline (`2022–2025`, `n=16` held-out test Beige Books, only 2 Down; FinRAG minus No-RAG Acc `-0.062, p=0.816`, Sharpe `-0.149, p=0.632`), we executed a **strictly label-free data-provenance audit and coverage expansion (`4y → 20y → 28y`)**, freezing `447` official Federal Reserve documents (`224` Greenbook/Tealbook A `1993–2020`, `223` Beige Books `1998–2025`; Train `1998–2017 n=159`, 41d gap, Dev `2018–2020 n=24`, 34d gap, Held-Out Test `2021–2025 n=40`).

1. **Primary Directional/Trading Null for 5-Year Embargoed Greenbooks:** Across 200 controlled `Qwen2.5-7B` calls (`5 × 40`, pinned GGUF SHA-256 `845dbda0...`, `0/200` invalid JSON), five-year-embargoed Greenbook-only RAG yields **no statistically significant evidence of improvement** over No-RAG: `GreenBook-RAG (DualTrack-FT)` scores Acc `0.250 [0.125, 0.400]`, Macro-F1 `0.226 [0.106, 0.351]`, and Net Sharpe `-0.546 [-1.362, +0.365]` vs. No-RAG `0.275 / 0.263 / -0.520` (paired Acc `-0.025 [-0.125, +0.075], p=0.751`; Macro-F1 `-0.037, p=0.735`; Sharpe `-0.026, p=0.553`; all Holm `p_H = 1.000`). At `n=40` (`Sharpe SE=0.447`, 80%-power MDE `1.25`), this null does not certify equivalence or rule out small effects.
2. **Contrastive Retrieval Gains (Pre-Specified Benchmarks 1A & 1B):** Fine-tuning `DualTrackBiEncoder` strictly on 159 pre-2018 FOMC cycles significantly improves cross-document FOMC alignment on unseen `2018–2020` cycles (`n=24`, pool `224`: MRR **`0.256`**, Hybrid RRF **`0.284`** vs. Frozen MiniLM `0.081`, `p < 0.009`; `R@10 0.667`) AND held-out time-gated macro-regime matching (`2021–2025, n=40`: **`P@3 0.542, nDCG@3 0.544`** vs. Frozen `0.375`, `p=0.0026`; vs. BM25 `0.383`, `p=0.0096`).
3. **Source-Swap Macro-F1 Discovery vs. Priced-In Market Absorption:** Swapping to zero-embargo time-gated historical Beige Books (`BeigeBook-RAG`) raises `Qwen2.5-7B` Macro-F1 by **`+0.162 [+0.023, +0.303]`** (`p=0.012`, **BH-FDR `p_BH=0.049`**, Holm `p_H=0.096`), Accuracy by `+0.150 [+0.025, +0.275]` (`p=0.017`), and Down-class recall from `22%` to `67%`, identifying the **5-year confidentiality lag** as the structural directional bottleneck. Yet **no model achieves significant excess net Sharpe** after 10 bps round-trip costs (`BeigeBook-RAG` Sharpe `-0.002 [-0.859, +0.972]` vs. Always Up `+0.169 [-0.721, +1.140]`), explained by our `N=223` event study showing Beige Book tone is already priced in by release time (`r=-0.500` with pre-VIX, `r=+0.584` with 90d `ΔIRX`, `r=+0.066` null 5-day drift) while confidential Greenbooks use **`2.3×` less hedging/uncertainty language** (`0.28%` vs. `0.64%`, `p=6.0×10^-21`).
4. **Zero-Leakage Gating & Traceable Citations:** Dual temporal gating (`public_release_date < q` AND `outcome_end < q`) removes **`54.3%`** (`363/669`) ungated look-ahead contamination (**`0/663`** gated) and delivers **`95.0%–97.5%`** retrieved-ID citation traceability with **`0.0%`** unsupported/future ISO dates. *Citation traceability is not evidence of an unpriced signal.*

---

## Pre-Specified Held-Out Results (`2021–2025`, `n = 40`)

All numbers reproduce directly from saved predictions via `RUN_ENV=cloud bash run_all.sh` (10,000 paired event bootstrap resamples, `seed=42`, 10 bps round-trip cost per active 5-day position, Sharpe annualized by `sqrt(8)`, `r_f = 0`).

| Pre-Specified System (`n=40`) | Accuracy [95% CI] | Macro-F1 [95% CI] | Bal. Acc. | Net Sharpe [95% CI] | Paired vs. Control: Macro-F1 (`p` / `p_H` / `p_BH`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| No-RAG LLM (`Qwen2.5-7B`) *(LLM Ctrl)* | 0.275 [0.150, 0.425] | 0.263 [0.129, 0.397] | 0.266 | -0.520 [-1.286, +0.397] | — |
| GreenBook-RAG (BM25, 5y lag) | 0.300 [0.175, 0.450] | 0.297 [0.152, 0.437] | 0.335 | -0.516 [-1.462, +0.352] | +0.034 (0.333 / 1.000 / 0.381) |
| GreenBook-RAG (DualTrack-FT, 5y lag) | 0.250 [0.125, 0.400] | 0.226 [0.106, 0.351] | 0.258 | -0.546 [-1.362, +0.365] | -0.037 (0.735 / 1.000 / 0.735) |
| **BeigeBook-RAG (Source Swap, 0y lag)** | **0.425** [0.275, 0.575] | **0.425** [0.263, 0.575] | **0.458** | -0.002 [-0.859, +0.972] | **+0.162** (0.012 / 0.096 / **0.049**) |
| DualTrack InfoGap-RAG (GB-FT + BB) | 0.375 [0.225, 0.525] | 0.365 [0.210, 0.515] | 0.398 | -0.073 [-0.955, +0.880] | +0.102 (0.053 / 0.266 / 0.106) |
| Supervised Text-Only *(Sup. Ctrl)* | **0.550** [0.400, 0.700] | 0.414 [0.302, 0.506] | 0.472 | +0.045 [-0.842, +0.988] | — |
| Supervised + GreenBook-RAG | 0.325 [0.175, 0.475] | 0.324 [0.185, 0.457] | 0.324 | -0.867 [-1.908, +0.008] | -0.090 (0.895 / 1.000 / 1.000) |
| Supervised + BeigeBook-RAG | 0.400 [0.250, 0.550] | 0.304 [0.196, 0.406] | 0.347 | +0.273 [-0.619, +1.234] | -0.109 (0.993 / 1.000 / 1.000) |
| Retrieval vote (BB-swap, BM25) | 0.450 [0.300, 0.600] | **0.438** [0.266, 0.591] | 0.436 | +0.164 [-0.688, +1.186] | — |
| Always Up (buy & hold) | 0.375 [0.225, 0.525] | 0.182 [0.122, 0.230] | 0.333 | +0.169 [-0.721, +1.140] | — |
| Majority (expanding) | 0.400 [0.250, 0.550] | 0.190 [0.133, 0.237] | 0.333 | n/a (0 trades) | — |

---

## Quickstart: Cloud (`RUN_ENV=cloud`) & Local (`RUN_ENV=local`)

```bash
# 1. Cloud-safe deterministic reproduction & full test suite (zero MPS, zero Ollama):
RUN_ENV=cloud bash run_all.sh

# 2. Google Cloud Vertex AI deployment (requires gcloud CLI & provisioned GCP project):
GCP_PROJECT_ID=<your-project> bash cloud/setup_gcp.sh
GCP_PROJECT_ID=<your-project> bash cloud/submit_training.sh

# 3. Local-only full retrain + 200-call Qwen2.5-7B re-execution (requires local ollama serve):
RUN_ENV=local RUN_TRAIN=1 RUN_LLM=1 bash run_all.sh
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), [`cloud/budget_guard.md`](cloud/budget_guard.md), and [`reproducibility_manifest_cloud.json`](reproducibility_manifest_cloud.json) for pinned versions, SHA-256 digests, and transparent cloud vs. local execution disclosures.

---

## Team Module Ownership & Author Contributions

| Module | Owner | Responsibility |
| :--- | :--- | :--- |
| `src/data_cleaning.py`, `src/validate_data.py`, `src/runtime.py`, `src/rag_pipeline.py`, `src/retrieval_train.py`, `src/leakage_test.py`, `src/auditable_example.py`, `cloud/*` | **Matthew Cheng** (Cheng Kam Fung) | 50-year provenance audit, versioned `v1.0.1` cleaning & loud validation, GCP Vertex AI migration (`RUN_ENV=cloud|local`), `DualTrackBiEncoder` contrastive training, full-corpus leakage diagnostic (`0/663` vs. `363/669`), and `2024-01-17` audit |
| `src/baselines.py`, `src/event_study.py`, `src/forecast_models.py`, `src/evaluate.py`, `src/evaluate_v1.py` | **Huahui Wu** | Non-LLM and supervised dual-track baselines, 28-year event study & 183-cycle Information-Gap analysis, paired bootstrap with Holm/BH adjustments, unified evaluator, and three-layer rationale audits |
| `src/llm_prompting.py`, `src/llm_experiments.py`, `app.py` | **Cyril Cheng** (Cheng Tsz Yiu) | Controlled `Qwen2.5-7B` (200 calls) & legacy `Llama 3` JSON inference, Gradio UI, and initial single-rater rationale annotations |
