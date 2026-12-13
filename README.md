# GreenBook-FinRAG

Time-Gated Retrieval-Augmented Generation (RAG) using authentic Federal Reserve **Greenbooks / Tealbook A PDFs** (subject to a strict 5-year public release lag) to interpret newly released **Federal Reserve Beige Books** and forecast 5-trading-day forward **SPY** direction.

---

## TA Compliance Rules

1. **Release-Date Gating:** Retrieval is gated strictly by `public_release_date` (`meeting_date + 5 years` for Greenbooks), never `meeting_date`.
2. **Zero Look-Ahead Bias:** Market outcome windows (`outcome_end_date`) of retrieved Greenbooks must close strictly prior to `query_date` (`public_release_date < query_date` **AND** `outcome_end_date < query_date`).
3. **Leakage Diagnostic:** Un-gated retrieval ablation is explicitly isolated in `src/leakage_test.py` as a **"Leakage Diagnostic"**, proving both why un-gated search leaks future information and that production `TimeGatedGreenBookRAG` achieves **0.0% leakage**.
4. **Core Experiment Scope:** 1 asset (`SPY`), 1 horizon (`5 trading days`), 1 ternary rule (`Up` > +1%, `Down` < -1%, else `Flat`).
5. **Auditable Example:** Deterministic date-audit table & programmatic assertion via `python -m src.auditable_example` (`2024-01-17` Beige Book).
6. **Decoupled Rationale Evaluation:** LLM rationales evaluated separately from directional accuracy in `src/evaluate.py`.
7. **Trading Execution:** Enter at next-day Open (`T+1` Open) through `T+6` Open, 10 bps (`0.0010`) transaction cost per active position, `Long (+1)` / `Short (-1)` / `Flat (0)`.

---

## Live Federal Reserve Data Pipeline (`src/data_ingestion.py`)

Running `python -m src.data_ingestion` automatically crawls, downloads, parses, and validates real Federal Reserve publications alongside live `yfinance` SPY OHLCV prices:

- **72 Official FOMC Tealbook A (Greenbook) PDFs (`2012–2020` meetings $\rightarrow$ `2017–2025` public releases):** Extracted via `pdfplumber` with bounding-box margin cropping to strip vertical margin watermarks and classification headers from the *Domestic Economic Developments and Outlook* section.
- **Outcome clock is `public_release_date`, not `meeting_date`.** For a Greenbook, `target_label` / `5d_SPY_Outcome` is the SPY move from the first open after the document became public (`T+1`) through five trading days later (`T+6`). The meeting-week return is not the label: the text was still secret then, and dating the outcome at the meeting would make `outcome_end_date` five years before release, so the second retrieval gate would never bind. Retrieval still requires both `public_release_date < query_date` and `outcome_end_date < query_date`.
- **No silent toy corpus.** If `federalreserve.gov` or `yfinance` fails, `run_ingestion()` raises `LiveDataUnavailableError` instead of writing the 12-document offline set or synthetic SPY and printing SUCCESS. `allow_offline_fallback=True` is the only way to opt into that dry run, and it is labeled `OFFLINE`.
- **32 Official Beige Book Releases (`2022–2025`):** Extracted cleanly from `<div id="article">` HTML summaries with automatic PDF fallback via `pdfplumber` and CID font-encoding validation.
- **Strict Zero-Empty Integrity Gate (`validate_processed_dataset`):** Asserts zero `NaN` values, zero empty/short texts, zero `(cid:...)` PDF font corruption, and exact 5-year lag arithmetic across all **104 records** before writing `data/processed_dataset.csv` (git-ignored per TA rules). Includes a deterministic offline fallback if `federalreserve.gov` is unreachable.

---

## Quickstart & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 1. Download & align live Fed Greenbook PDFs + Beige Books + SPY market data
python -m src.data_ingestion

# 2. Run TA Rule 5 Auditable Example (2024-01-17 Beige Book proof)
python -m src.auditable_example

# 3. Run TA Rule 3 Leakage Diagnostic (0% Production Leakage vs. Un-Gated Ablation)
python -m src.leakage_test

# 4. Run End-to-End Integration Wiring
python main.py
```

---

## Team Module Ownership

| Module | Owner | Responsibility |
| :--- | :--- | :--- |
| `src/data_ingestion.py`, `src/rag_pipeline.py`, `src/leakage_test.py`, `src/auditable_example.py`, `main.py` | **Architecture / RAG Lead** | Live Fed PDF/HTML ingestion, `all-MiniLM-L6-v2` + `FAISS` time-gated RAG, TA Rule 3 & Rule 5 proofs |
| `src/baselines.py`, `src/evaluate.py` | **Charles** (`feat/baselines-eval`) | Majority, Always-Up, Historical momentum/reversal, zero-shot FinBERT, and the No-RAG LLM wrapper (same `generate_prediction` call with empty `retrieved_docs`). Accuracy, Macro-F1, Sharpe net of 10 bps, bootstrap CIs, paired bootstrap, rationale checks |
| `src/llm_prompting.py`, `app.py` | **Cyril** (`feat/llm-gradio`) | Local Ollama (`llama3`) JSON inference (`generate_prediction`) and the Gradio UI. The No-RAG wrapper stays in Charles's file and calls this function |

---

## Final results (32 Beige Books, 2022–2025)

Scored from Cyril's 64-row run (`results/llm_predictions.csv`: 32 FinRAG + 32 No-RAG, all valid, all human-scored). The copy attached to PR #1 was re-saved in Excel, which rewrote `2022-01-12` as `12/1/2022`. `load_llm_predictions` now replaces those dates with `public_release_date` from the dataset. With that correction the future-date rate is 0% for both systems. The log's 9% and 22% figures are the Excel artifact.

Retrieval was rechecked locally: FinRAG's three Greenbooks match time-gated retrieval for 32/32 Beige Books, and none has `public_release_date` or `outcome_end_date` on or after the query date.

| System | Accuracy | Macro-F1 | Sharpe net of 10 bps [95% CI] | Human rationale score |
| :--- | ---: | ---: | :--- | ---: |
| FinRAG traded (fade Up/Down) | 0.500 | 0.462 | +1.21 [+0.25, +2.32] | 1.84 |
| No-RAG traded (fade Up/Down) | 0.375 | 0.376 | +0.92 [-0.03, +1.78] | 1.19 |
| FinRAG stated (unfaded) | 0.250 | 0.216 | -1.41 [-2.52, -0.46] | 1.84 |
| Always Up | 0.375 | 0.182 | -0.06 [-1.07, +1.02] | — |
| Historical reversal | 0.312 | 0.311 | +0.44 [-0.56, +1.35] | — |

The model's own Up/Down words are unchanged in `results/llm_predictions.csv`. The book does the opposite: stated Up is sold, stated Down is bought, Flat stays flat. That is not a Sharpe of +1.41. The 10 bps cost is paid either way, so negating the old -1.41 leaves the cost on the wrong side. Recomputed on the same 32 books, the faded FinRAG book is accuracy 0.500, Macro-F1 0.462, net Sharpe **+1.21 [+0.25, +2.32]**, cumulative net return +40.0% over 29 trades. Against the stated book the Sharpe gap is +2.62 (paired p=0.004) and the accuracy gap is +0.25 (paired p=0.045).

Faded FinRAG also beats the retrieval vote (Sharpe p=0.001) and historical momentum (Sharpe p=0.011). It does not clear Always Up (Sharpe p=0.077) or the reversal baseline (Sharpe p=0.109) on this sample. The fade was chosen after the stated book came out significantly negative, so it is an execution rule fit on these 32 events, not a new model run. Rationales are still scored against what the model wrote.
