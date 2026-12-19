# Final Course Submission Checklist (`GreenBook-FinRAG`, `v1.0.1`)

Track every COMP 4221 final submission requirement, cloud-migration artifact, and remaining blocking TODO before submitting.

---

## Blocking TODOs (Must Complete Before Final Submission)

- [ ] **Embed final video presentation URL (`VIDEO_LINK_PLACEHOLDER`):** Once PowerPoint slides and portrait video recording are finalized, replace `VIDEO_LINK_PLACEHOLDER` in [`report/final_report.tex`](report/final_report.tex) (title block + Appendix Table 7) and [`README.md`](README.md), then recompile `report/final_report.pdf` via `(cd report && tectonic final_report.tex)`.
- [ ] **Verify GitHub repository visibility:** [`https://github.com/matthewkfc/GreenBook-FinRAG`](https://github.com/matthewkfc/GreenBook-FinRAG) is currently **private** (`isPrivate: true`). Change visibility to public or add course instructors/TAs as collaborators before final grading.
- [ ] **Optional live GCP Vertex AI execution & measured billing:** `gcloud` CLI was unavailable locally, so actual GCP spend is `$0.00` (disclosed honestly in report Section 4, Section 7, Appendix B, and `reproducibility_manifest_cloud.json`). Execute `cloud/setup_gcp.sh` and `cloud/submit_training.sh` in a provisioned GCP project if live cloud billing/container digest logs are required.

---

## Verified Submission Requirements (All Passing)

### 1. Official ACL Format & Strict Page Budget
- [x] **Official ACL LaTeX template:** `report/acl.sty`, `report/acl_natbib.bst`, `report/custom.bib` (`\usepackage[final]{acl}`).
- [x] **Main body $\le 6$ pages:** Verified **exact 6 pages** (Pages 1–6: Title, Abstract, Sections 1–8 including Limitations & Conclusion; zero orphan abstract lines, zero Overfull hbox warnings).
- [x] **Acknowledgements / Author Contributions + References beyond main body:** **Exact Page 7** naming Matthew Cheng (Cheng Kam Fung), Cyril Cheng (Cheng Tsz Yiu), Huahui Wu — zero `"Charles"` labels.
- [x] **Appendix 1–2 pages:** **Exact 2 pages** (Pages 8–9): Appendix A (50-year coverage audit, Part C label-free null-audit log, `v1.0.1` data dictionary summary), Appendix B (GCP architecture, `$0.48` est. vs `$0.00` actual cost disclosure, pinned manifest), Appendix C (controlled prompt, strict 0–2 semantic rubric, exploratory fade & threshold-sensitivity tables).
- [x] **GitHub URL embedded in PDF:** `https://github.com/matthewkfc/GreenBook-FinRAG` on Page 1 & Page 8.
- [x] **Video placeholder clearly marked in PDF:** `VIDEO_LINK_PLACEHOLDER` on Page 1 & Page 8 (no fabricated link).

### 2. Cloud Portability, Data Dictionary & Versioned Cleaning (`v1.0.1`)
- [x] **Cloud infra created:** `cloud/Dockerfile`, `cloud/requirements-cloud.txt`, `cloud/gcs_paths.yaml`, `cloud/setup_gcp.sh`, `cloud/submit_training.sh`, `cloud/budget_guard.md`.
- [x] **Zero hardcoded MPS or Ollama in cloud paths:** Verified via grep + `RUN_ENV=cloud` unit tests (`src/runtime.py`).
- [x] **Rebuilt versioned data dictionary & cleaning (`v1.0.1`):** `data/data_dictionary.yaml`, `data/DATA_DICTIONARY.md`, `data/DATA_QUALITY_REPORT.md`, `data/COVERAGE_AVAILABILITY.md`, `src/data_cleaning.py`, `src/validate_data.py`, `tests/test_data_cleaning.py`; staged in `data/raw/`, `data/interim/`, `data/processed/v1/` (legacy `data/processed_dataset.csv` preserved untouched).
- [x] **Loud validator passes:** `447` docs (`224` GB/TB `1993–2020`, `223` BB `1998–2025`), `0` missing texts/labels, `0` duplicates, `0` embargo violations, `0/447` Tealbook vertical-tab artifacts, gaps `41d` (Train→Dev) & `34d` (Dev→Test).

### 3. Figures, Tables, Statistical Rigor & Reproducibility
- [x] **4 publication-grade ACL figures (visually verified):** `fig1_timeline.pdf`, `fig2_heldout_ci.pdf`, `fig3_retrieval_benchmarks.pdf`, `fig4_event_study_infogap.pdf`.
- [x] **Main & Appendix Tables (1–8):** Held-out comparison (`n=40`) with Accuracy, Macro-F1, Bal. Acc., Net Sharpe, 95% CIs, paired diffs, Holm/BH adjusted `p`-values; side-by-side `4y vs 20y vs 28y` window comparison; 3-layer rationale audit (`200` `Qwen2.5-7B` calls + legacy `Llama 3`); `2024-01-17` audit proof + per-class P/R/F1 & 3×3 confusion matrices; 50-year coverage table; Part C audit log; pinned manifest; exploratory fade & threshold sensitivity.
- [x] **Full-corpus leakage diagnostic verified:** Gated `0/663 (0.0%)` vs. Ungated `363/669 (54.3%)`.
- [x] **Honest scientific claims:** Primary 5-year-embargoed Greenbook forecasting null preserved clearly ("no statistically significant evidence", not "proves no improvement"); Source-Swap Macro-F1 gain (`+0.162`, `p_BH=0.049`) distinguished clearly from null trading Sharpe (`-0.002` vs. Always Up `+0.169`); all exploratory fades & reused full-sample `+1.210` isolated and labeled exploratory.
- [x] **End-to-end cloud verification passing:** `RUN_ENV=cloud bash run_all.sh` & `21/21` unit tests pass.
- [x] **GitHub synchronized:** Clean commit pushed to `https://github.com/matthewkfc/GreenBook-FinRAG` with raw PDFs/datasets git-ignored and all code, cloud configs, documentation, scored predictions, figures, and report PDF tracked.
