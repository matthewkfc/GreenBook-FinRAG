# Final Course Submission Checklist (`GreenBook-FinRAG`, `v1.0.1` + `v2.0`)

Track every COMP 4221 final submission requirement, peer-review audit resolution (Items 3–8), cloud-migration artifact, and remaining blocking TODO before submitting.

---

## Remaining Blocking TODOs

- [ ] **Upload final presentation video & replace `VIDEO_LINK_PLACEHOLDER`:** Narrated slide + presenter portrait video is rendered locally at `presentation/GreenBook_FinRAG_Presentation.mp4` (from `presentation/GreenBook_FinRAG_Presentation.pptx` + `Photo - CHENG Kam Fung(20872502).jpg`). Upload to YouTube / Google Drive / HKUST Panopto, replace `VIDEO_LINK_PLACEHOLDER` in [`report/final_report.tex`](report/final_report.tex) (Page 1 & Appendix Table 8) and [`README.md`](README.md), recompile `report/final_report.pdf`, and re-run `python scripts/audit_report_numbers.py`.
- [ ] **Optional live GCP Vertex AI execution & measured billing:** `gcloud` CLI was unavailable locally, so actual billed GCP spend is `$0.00` (disclosed honestly in Section 4, Section 7, Appendix B, and `reproducibility_manifest_cloud.json`; estimated Spot cost `$0.48`/run).

---

## Verified Submission & Peer-Review Audit Requirements (All Passing)

### 1. Public GitHub & External Reproducibility (Audit Item 8)
- [x] **Public GitHub repository:** [`https://github.com/matthewkfc/GreenBook-FinRAG`](https://github.com/matthewkfc/GreenBook-FinRAG) verified **PUBLIC** and embedded on Page 1 & Appendix Table 8.
- [x] **One-command external corpus fetcher + SHA-256 verifier:** [`scripts/fetch_corpus.py`](scripts/fetch_corpus.py) (`--v1-only`, `--verify-only`) reproduces git-ignored official Federal Reserve & market corpora with manifest hash checks.
- [x] **Comprehensive full-table & full-text numeric auditor:** [`scripts/audit_report_numbers.py`](scripts/audit_report_numbers.py) verifies **265 exact table cells, prose claims, and PDF integrity guards** across `final_report.tex` and `final_report.pdf` (100% pass).

### 2. Official ACL Format & Strict Page Budget
- [x] **Official ACL LaTeX template:** `report/acl.sty`, `report/acl_natbib.bst`, `report/custom.bib` (`\usepackage[final]{acl}`).
- [x] **Main body $\le 6$ pages:** Verified **exact 6 pages** (Pages 1–6: Title, Abstract, Sections 1–8).
- [x] **Acknowledgements / Author Contributions + References:** **Exact Page 7** naming Matthew Cheng (Cheng Kam Fung), Cyril Cheng (Cheng Tsz Yiu), Huahui Wu — zero `"Charles"` team labels.
- [x] **Appendix 1–2 pages:** **Exact 2 pages** (Pages 8–9): Appendix A (50y coverage audit, exact `0/663` vs `363/669` slot-accounting table, `v2.0` Figure 5, label-free audit log) and Appendix B (GCP cost/reproducibility manifest, controlled prompt, 0–2 rubric, exploratory fade & threshold sensitivity).

### 3. Peer-Review Audit Resolutions (Items 3–7)
- [x] **Item 3 (28y expansion, test reuse, 1B purity, Qwen2.5 deviation):** Trigger reason, stopping rule, post-null expansion & second-stage test-reuse disclosures, and side-by-side `4y vs 20y vs 28y` Table 2 all appear in the **main body**; Benchmark 1B explicitly confirmed **strictly frozen evaluation only**; `Qwen2.5-7B` proposal deviation explicitly justified (pinned digest `845dbda0...`, `0/200` invalid JSON, cloud vLLM parity) with legacy `Llama 3` preserved side-by-side.
- [x] **Item 4 (Source-Swap honesty):** Primary Greenbook FinRAG vs No-RAG null (`Acc 0.250 vs 0.275`, `Sharpe -0.546 vs -0.520`, `Holm p_H=1.000`) headlines Title & Abstract; Source-Swap `BeigeBook-RAG` explicitly demoted to **secondary / borderline** (`p_BH=0.049`, **Holm non-significant `p_H=0.096`**, Sharpe `-0.002` < Always Up `+0.169`).
- [x] **Item 5 (Leakage denominator accounting):** Exact per-query accounting for `0/663` gated vs `363/669` (`54.3%`) ungated explained in main body + Appendix Table 6 (`BB_1998_01_21`: 0, `BB_1998_03_18`: 1, `BB_1998_05_06`: 2, remaining 220×3 = 660 → `663` + `6` unfilled embargo slots = `669`).
- [x] **Item 6 (Event-study autocorrelation):** Bartlett-kernel **Newey–West HAC (`lag=4`)** (verified to 8 decimals vs `statsmodels`) and **moving-block bootstrap (`block=4`, 10,000 resamples)** added to `src/event_study.py`, Figure 4, and main body; event study and `2.3×` hedging gap explicitly labeled **descriptive/exploratory** (noting `GB-vs-VIX` weakens to non-significant `p_HAC=0.095`).
- [x] **Item 7 (Citation traceability ≠ semantic faithfulness):** Explicit separation of L1 traceability (`95.0–97.5%`), L2 date compliance (`0%` future), L3 automated heuristic (`0–2.5%` ungrounded `%`), No-RAG structural `0%` caveat, and legacy 4y **single-rater (no $\kappa$)** disclosure.

### 4. Pre-Registered `v2.0` 12-District + Board-of-Governors + Pristine 2026 Extension
- [x] **Pre-registered before scoring:** [`docs/PREREGISTERED_DISTRICT_PROTOCOL.md`](docs/PREREGISTERED_DISTRICT_PROTOCOL.md) committed prior to evaluating `2021–2025` or `2026`.
- [x] **3,696 total official Fed docs ingested & FinBERT-scored:** `447` (`v1.0.1`) + `2,770/2,772` 12-district Beige Books + `471` FOMC Statements/Minutes (verified Minutes lags `[19d, 58d]`) + `8` **100% pristine `2026` Beige Books**.
- [x] **Honest reporting across all splits:** Monotonic 16y pre-test WF gain (`-0.149 → +0.306`, `n=128`), honest 2021–2025 null (`-0.154`, `p_H=1.000`), and pristine 2026 down-market preservation (`Always Up -1.494` vs `A3 +0.049`, `Secondary LogReg +0.069`; wide `n=8` CIs spanning zero).

### 5. Cloud Portability, Tests & Presentation
- [x] **End-to-end cloud verification passing:** `RUN_ENV=cloud bash run_all.sh` passes all 22 unit tests, 5 figures, PDF compile, and 265/265 numeric report audit checks.
- [x] **PowerPoint deck & portrait narrated video:** Built 12-slide widescreen HKUST-themed deck [`presentation/GreenBook_FinRAG_Presentation.pptx`](presentation/GreenBook_FinRAG_Presentation.pptx) (`1.2 MB`, embedded figures + speaker notes) and HD 1080p narrated presenter-portrait video `presentation/GreenBook_FinRAG_Presentation.mp4` (`1920×1080`, 30fps H.264, 48kHz stereo AAC, `12.3 min / 39.7 MB`, verified visually on extracted MP4 frames).
