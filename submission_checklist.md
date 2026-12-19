# Final Course Submission Checklist (`GreenBook-FinRAG`, `v1.0.1` + `v2.0` + `v4.0`)

Track every COMP 4221 final submission requirement, peer-review audit resolution (Items 3–8), `v4.0` Bayes-calibrated Shadow Greenbook paradigm shift, cloud-portability disclosure, TED-Talk presentation video, and remaining blocking TODO before submitting.

---

## Remaining Blocking TODOs

- [ ] **Upload final presentation video & replace `VIDEO_LINK_PLACEHOLDER`:** Narrated 15-slide TED-Talk + presenter portrait video is rendered locally at `presentation/GreenBook_FinRAG_Presentation.mp4` (`1920×1080`, `30 fps`, `H.264/AAC 48 kHz`, `18.29 min`, `58.71 MB`, voiced with Microsoft `en-US-AndrewMultilingualNeural` dynamic fast/slow TED-Talk cadence from `presentation/TED_TALK_SCRIPT.md` + `presentation/GreenBook_FinRAG_Presentation.pptx` + `Photo - CHENG Kam Fung(20872502).jpg`). Upload to YouTube (Unlisted) / Google Drive / HKUST Panopto, replace `VIDEO_LINK_PLACEHOLDER` in [`report/final_report.tex`](report/final_report.tex) (Page 1 & Appendix Table 10) and [`README.md`](README.md), recompile `report/final_report.pdf`, and re-run `python scripts/audit_report_numbers.py`.
- [ ] **Optional live GCP Vertex AI execution & measured billing:** `gcloud` CLI was unprovisioned locally, so **live GCP was not executed (actual billed GCP spend = `$0.00`)**; all reported empirical results executed locally on Apple M1 Max while cloud portability (`cloud/`, `RUN_ENV=cloud` `cuda→cpu` + vLLM) is verified via unit tests and documented transparently (`$0.48` estimated Spot cost/run).

---

## Verified Submission & Peer-Review Audit Requirements (All Passing)

### 1. Public GitHub & External Reproducibility (Audit Item 8)
- [x] **Public GitHub repository verified (`HTTP/2 200` unauthenticated):** [`https://github.com/matthewkfc/GreenBook-FinRAG`](https://github.com/matthewkfc/GreenBook-FinRAG) embedded on Page 1 & Appendix Table 10.
- [x] **One-command external corpus fetcher + SHA-256 verifier:** [`scripts/fetch_corpus.py`](scripts/fetch_corpus.py) (`--v1-only`, `--verify-only`) reproduces all git-ignored official Federal Reserve, Minneapolis Fed 12-district, Philadelphia Fed (`GBweb_Row_Format.xlsx`), and market corpora with SHA-256 checks; step-by-step instructions prominent in [`README.md`](README.md).
- [x] **Comprehensive full-table & full-text numeric auditor:** [`scripts/audit_report_numbers.py`](scripts/audit_report_numbers.py) verifies **353 / 353 exact table cells, prose claims, and PDF integrity guards** across `v1.0.1`, `v2.0`, and `v4.0` in both `final_report.tex` and `final_report.pdf` (100% pass).

### 2. Official ACL Format & Strict Page Budget (9 Pages Total)
- [x] **Official ACL LaTeX template:** `report/acl.sty`, `report/acl_natbib.bst`, `report/custom.bib` (`\usepackage[final]{acl}`).
- [x] **Page budget accounting (exact 9pp):** **Main body = exact 6 pages (Pages 1–6: Title, Abstract, Sections 1–8)** — excluding References, Acknowledgements/Author Contributions (**Page 7**), and Appendix (**exact 2 pages, Pages 8–9**; allowed 1–2 pages per course specification).
- [x] **Rich visuals & tables:** **7 multi-panel publication figures** (`fig1`..`fig7`: 5 in main body + 2 in appendix) and **11 quantitative tables** (6 in main body + 5 in appendix).
- [x] **Author roster consistent:** Matthew Cheng (Cheng Kam Fung), Cyril Cheng (Cheng Tsz Yiu), Huahui Wu — zero `"Charles"` team labels anywhere.

### 3. Peer-Review Audit Resolutions (Items 3–7) & `ContSh` Audit Fix
- [x] **Item 3 (28y expansion, test reuse, 1B purity, Qwen2.5 deviation):** Trigger reason, stopping rule, researcher-DoF / test-reuse disclosures, and side-by-side `4y/20y/28y` Table 2 in main body; Benchmark 1B confirmed **strictly frozen evaluation only**; `Qwen2.5-7B` deviation explicitly justified with legacy `Llama 3` preserved side by side.
- [x] **Item 4 (Primary null vs. Source-Swap):** Primary 5y-embargoed Greenbook-RAG vs. No-RAG null (`Acc 0.250 vs 0.275, Sharpe -0.546 vs -0.520, Holm p_H=1.000`) headlines Title, Abstract, and Table 1; Source-Swap `BeigeBook-RAG` stays secondary/borderline (`p_BH=0.049`, Holm `p_H=0.096`, Sharpe `-0.002 < +0.169`).
- [x] **Item 5 (Exact leakage denominator accounting):** `0/663` gated vs. `363/669` (`54.3%`) ungated reconciled via exact per-query early-1998 embargo-slot table (`663 + 6 unfilled = 669`, Appendix Table 8).
- [x] **Item 6 (Autocorrelation-robust HAC event study):** Newey–West HAC (`lag=4`) + moving-block bootstrap (`block=4`, 10k resamples) in `src/event_study.py`, Figure 2, and main body; explicitly labeled descriptive/exploratory (`GB-vs-VIX` weakens to non-significant `p_HAC=0.095`).
- [x] **Item 7 (Citation traceability ≠ semantic faithfulness):** Decoupled L1 traceability (`95.0–97.5%`), L2 date compliance (`0%` future), L3 automated heuristic (`0–2.5%`), structural `0%` No-RAG caveat, and legacy 4y single-rater (no $\kappa$) disclosure.
- [x] **`ContSh` centering bug fixed:** Audited and zero-centered secondary continuous proxy score in `src/district_nlp_models.py`, removing earlier permanent `-0.25` short-bias artifact (`pristine_2026` `ContSh +1.341/+1.242` corrected to `+0.106 / -1.209`, matching ternary signs).

### 4. New Approach `v4.0` Bayes-Calibrated Shadow Greenbook (LUPI) & `v2.0`
- [x] **Greenbook repurposed as Bayes-calibrated training-time teacher (`src/shadow_greenbook.py`):** Strict 5-calendar-year batch embargo asserted on **`1,544 / 1,544` expanding folds (`0` violations)** across `183/183` official Philadelphia Fed numerical Greenbooks + `2,770` 12-district reports + `471` FOMC docs (labeled post-hoc/exploratory redesign; zero test-label tuning).
- [x] **10/10 Holm-significant macro wins (`p_H <= 0.027`, `p_BH <= 0.017`):** Beats both Stale 5y GB RAG and all 12 market signals on Sustained 2Q Slowdown (`AUROC 0.938`, `p_H<0.001`), Staff Slowdown (`0.906 / Acc 0.920 / F1 0.854 / Brier 0.0720`, `p_H=0.017`), Labor Deterioration (`0.789 / Acc 0.817 / Brier 0.1471`, `p_H=0.014`), Industrial Contraction (`0.850`, `p_H=0.027`), and `ΔUNEMP` (`R²=+0.467, r=+0.711`, `p_H=0.027`); wins High-Vol AUROC vs. Stale (`0.689`, `p_H=0.040`) and cuts 20y SPY Vol (`p_H<0.001`) & MDD (`-53.0%→-20.6%`, `p_BH=0.029`), while honestly disclosing non-significant ΔSharpe (`+0.885` vs `+0.745`, `p=0.179`; `2021–2026` equity Sharpe null).

### 5. Cloud-Portable Pipeline & TED-Talk 15-Slide Presentation Deliverables
- [x] **End-to-end verification passing:** `RUN_ENV=cloud bash run_all.sh` passes all 23 unit tests, 7 figures, PDF compile, and `353 / 353` numeric report audit assertions.
- [x] **Upgraded `v4.0` 15-slide PowerPoint, TED-Talk script & expressive neural-voice 1080p video:** Built & visually verified [`presentation/GreenBook_FinRAG_Presentation.pptx`](presentation/GreenBook_FinRAG_Presentation.pptx) (15 slides, all 7 figures), wrote [`presentation/TED_TALK_SCRIPT.md`](presentation/TED_TALK_SCRIPT.md) with fast/slow stage pacing cues, and rendered [`presentation/GreenBook_FinRAG_Presentation.mp4`](presentation/GreenBook_FinRAG_Presentation.mp4) with Microsoft `en-US-AndrewMultilingualNeural` dynamic fast/slow TED-Talk cadence + studio presenter portrait PiP (git-ignored due to size — ready for external upload).
