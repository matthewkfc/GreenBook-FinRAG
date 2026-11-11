# GreenBook-FinRAG
Time-Gated Retrieval-Augmented Generation using Federal Reserve Greenbooks (5-year public release lag) to interpret Beige Book releases and forecast 5-day forward SPY direction.

## TA Compliance Rules
1. **Release-Date Gating:** Retrieval gated strictly by `public_release_date` (`meeting_date + 5 years` for Greenbooks), never `meeting_date`.
2. **Zero Look-Ahead Bias:** Market outcome window (`outcome_end_date`) of retrieved examples must close strictly prior to `query_date`.
3. **Leakage Diagnostic:** Un-gated retrieval explicitly isolated in `src/leakage_test.py` as a "Leakage Diagnostic".
4. **Core Experiment Scope:** 1 asset (`SPY`), 1 horizon (`5 trading days`), 1 ternary rule (`Up` above +1%, `Down` below -1%, else `Flat`).
5. **Auditable Example:** Deterministic date-audit table via `python -m src.auditable_example`.
6. **Decoupled Rationale Evaluation:** Rationales evaluated separately from directional accuracy in `src/evaluate.py`.
7. **Trading Execution:** Enter at next-day open (`T+1` Open), 10 bps transaction cost per trade, Long (+1) / Short (-1) / Flat (0).
