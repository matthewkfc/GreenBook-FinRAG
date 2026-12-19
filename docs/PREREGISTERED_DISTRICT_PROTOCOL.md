# Pre-Registered Protocol: 12-District Beige Book & Board of Governors Multi-Document NLP Extension (`v2.0`)

**Timestamp (UTC):** `2026-12-19T06:58:00Z`
**Status:** **PRE-REGISTERED & FROZEN PRIOR TO SCORING `2021–2025` OR `2026` TEST LABELS**

---

## 1. Scientific Motivation & Honest Disclosure

Our `v1.0.1` 28-year evaluation (`1998–2025`) established that:
1. Five-year-embargoed Greenbook-only retrieval yields **no statistically significant evidence of improvement** over No-RAG `Qwen2.5-7B` on `2021–2025` (`n=40`; Acc `0.250 vs 0.275`, Sharpe `-0.546 vs -0.520`, Holm $p_H = 1.000$).
2. National Summary Beige Book tone strongly reflects already-public pre-release macro state (`VIX`, `90d ΔIRX`), leaving null post-release 5-day drift.
3. Secondary Source-Swap (`BeigeBook-RAG`, zero 5-year embargo) improved Macro-F1 (`+0.162`, BH $p_{\text{BH}}=0.049$, Holm $p_H=0.096$) but did not beat `Always Up` on Net Sharpe (`-0.002` vs `+0.169`).

**Test-Reuse Disclosure:** Because `2021–2025 (n=40)` was previously evaluated in `v1.0.1`, any new model evaluated on `2021–2025` is subject to second-stage researcher degrees of freedom and MUST be disclosed transparently as a **second-stage / post-v1 extension** on `2021–2025`. To provide a **100% pristine, zero-reuse out-of-sample test**, we additionally collect all **8 brand-new 2026 Beige Book releases (`2026-01-14` through `2026-11-25`)** with complete `SPY` trading history through `2026-12-18`, which have NEVER been inspected or scored by any prior experiment.

---

## 2. New Official Multi-Document NLP Data Sources (Strictly Time-Gated)

1. **12 Federal Reserve District Beige Book Reports (`1998–2026`, `231 × 12 = 2,772` district docs):**
   - Source: Federal Reserve Bank of Minneapolis structured Beige Book archive (`https://www.minneapolisfed.org/beige-book-reports/{YYYY}/{YYYY}-{MM}-{code}`) for all 12 districts: Atlanta (`at`), Boston (`bo`), Chicago (`ch`), Cleveland (`cl`), Dallas (`da`), Kansas City (`kc`), Minneapolis (`mi`), New York (`ny`), Philadelphia (`ph`), Richmond (`ri`), San Francisco (`sf`), St. Louis (`sl`), plus National Summary (`su`) aligned to exact `federalreserve.gov` public release dates (`public_release_date`).
   - Economic Rationale: `SPY` market capitalization is heavily concentrated in financial-center (`NY`), mega-cap technology (`SF`), and industrial/energy (`CH`, `DA`, `BO`) activity; National Summary prose smooths away cross-district divergence, dispersion, and localized credit/activity inflections.

2. **Board of Governors Policy Communications (`1998–2026`, strictly `public_release_date < query_date`):**
   - **FOMC Policy Statements** (`federalreserve.gov/monetarypolicy/fomchistoricalYYYY.htm` & `fomccalendars.htm`): `public_release_date = meeting_end_date` (14:00 ET). Strictly gated `statement_pub_date < query_date`.
   - **FOMC Minutes** (same archive pages): `public_release_date` parsed explicitly from the official `"Released <Month Day, Year>"` timestamp (~3 weeks after meeting, NOT meeting date!). Strictly gated `minutes_pub_date < query_date`.
   - **Monetary Policy Reports (MPR / Humphrey–Hawkins)** (`federalreserve.gov/monetarypolicy/publications/mpr_default.htm` & `boarddocs/hh/`): semiannual reports strictly gated `mpr_pub_date < query_date`.

3. **Unchanged Execution & Statistical Contract (100% TA-Compliant):**
   - Target: 5-trading-day open-to-open `SPY` return ($T+1$ Open $\rightarrow$ $T+6$ Open); ternary label `Up > +1.0%`, `Down < -1.0%`, else `Flat`.
   - Primary trading rule: `Up -> +1`, `Down -> -1`, `Flat -> 0`; `10 bps` (`0.0010`) round-trip cost per active position; annualized Sharpe $\times\sqrt{8}$, $r_f = 0$; 10,000 paired event bootstrap resamples (`seed=42`) with Holm–Bonferroni & Benjamini–Hochberg family corrections.
   - Secondary risk-managed sizing rule (explicitly labeled secondary): continuous conviction position $w_t \in [-1, +1]$ with proportional transaction cost $0.0010 \cdot |w_t|$.

---

## 3. Chronological Splits & Strictly Pre-Test Model Selection

- **Train:** `1998-01-21` to `2017-11-29` (`n=159` Beige Books).
- **Dev:** `2018-01-17` to `2020-12-02` (`n=24` Beige Books; 41-day gap after Train).
- **Expanding Walk-Forward Validation inside Pre-Test Window (`2005–2020`, `n=127` OOS events):** Fits all scalers, district weights, and classifiers strictly on expanding history `< t` to evaluate temporal stability across multiple macro cycles (2008 GFC, 2011 Euro crisis, 2015–2018 hiking, 2020 COVID) WITHOUT EVER touching `2021–2025` or `2026`.
- **Second-Stage Held-Out Test:** `2021-01-13` to `2025-11-26` (`n=40`, 34-day gap after Dev). Scored **ONCE** after freezing.
- **Pristine Forward Out-of-Sample Holdout:** `2026-01-14` to `2026-11-25` (`n=8`, 49-day gap after `2025-11-26`). Scored **ONCE** after freezing; zero prior exposure.

---

## 4. Candidate NLP Architectures & Pre-Registered Freezing Rule

All feature subsets, district-weighting methods (GDP/equity-center priors, Ridge/ElasticNet/Huber learned weights, cross-district dispersion/breadth/momentum, Board-of-Governors policy-divergence interactions, district-vector time-gated RAG), classifiers (Logistic, Ridge/ElasticNet expected-return + Bayes-optimal 10 bps cost-adjusted thresholds, GBDT/RF, calibrated ensemble), and hyperparameters will be compared **strictly on `2005–2020` Expanding Walk-Forward OOS + `2018–2020` Dev**.

- **Pre-Registered Selection Metric (Pre-Test Only):**
  $$\text{SelectionScore} = 0.60 \cdot \text{WF\_Sharpe}_{2005\text{--}2020} + 0.40 \cdot \text{Dev\_Sharpe}_{2018\text{--}2020}$$
  subject to stability constraints: (1) active trades $\ge 40\%$ of events in WF and Dev (preventing sparse-trade luck), and (2) `WF Macro-F1 >= 0.30` (preventing trivial single-class collapse).
- **Frozen Ablation Suite to Score ONCE on `2021–2025 (n=40)` and `2026 (n=8)`:**
  1. `Ablation 1`: National-Summary + Macro Only (same selected architecture/rule)
  2. `Ablation 2`: 12-District Weighted NLP (learned district weights + dispersion + breadth + $\Delta$)
  3. `Ablation 3`: 12-District + Board of Governors Policy NLP (`FOMC Statement` + `FOMC Minutes` + `Policy-Economy Divergence`)
  4. `Primary v2.0`: 12-District + Board of Governors + Time-Gated Historical RAG (`Greenbook` + `BeigeBook` District-Analog)
  5. `LLM v2.0`: Controlled `Qwen2.5-7B` with Structured 12-District Scorecard + Time-Gated Board of Governors Summary + Time-Gated Analogs (`40 + 8 = 48` calls, same pinned GGUF digest `845dbda0...`).

All outcomes—positive, borderline, or null—will be reported verbatim with paired 95% CIs and Holm/BH adjustments.
