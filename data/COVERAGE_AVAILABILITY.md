# Historical Coverage Availability Reconnaissance (`1970–2025`)

Purpose: Strictly **label-free** data-provenance reconnaissance of official Federal Reserve archives (`federalreserve.gov`) and Yahoo Finance (`yfinance`) market series across 55 years (`1970–2025`), performed **before** scoring held-out test labels, to establish an objective historical expansion boundary and stopping criterion.

---

## 1. Market Data Earliest Availability (`yfinance`, verified 2026-12-19)

| Ticker | Role in Experiment | Earliest Date | Latest Date | Total Daily Rows | Pre-1993 Usable for SPY Task? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`SPY`** | **Pre-specified single target asset** (SPDR S&P 500 ETF) | **`1993-01-29`** | `2025-12-31` | `8,288` | **No** (ETF inception Jan 29, 1993) |
| `^VIX` | Observable pre-query market stress / volatility | `1990-01-02` | `2025-12-31` | `9,067` | Partial (`1990+` only) |
| `^IRX` | Observable pre-query monetary-policy rate proxy (13-wk T-bill) | `1970-01-02` | `2025-12-31` | `14,019` | Yes |
| `^GSPC` | S&P 500 cash index (non-tradable; lacks ETF volume/open fill) | `1970-01-02` | `2025-12-31` | `14,121` | **Excluded** (violates pre-specified 1-asset `SPY` rule) |

---

## 2. Era-by-Era Federal Reserve Corpus Availability (`1970–2025`)

*Note: Greenbook/Tealbook A documents become publicly available 5 calendar years after their FOMC meeting (`public_release_date = meeting_date + 5y`). Therefore, querying Beige Books in year $Y$ requires Greenbook meetings from year $Y-5$ or earlier.*

| Coverage Era | Greenbook / Tealbook A Meetings (`federalreserve.gov`) | Greenbook Format & Text Extractability | OCR Needed? | Beige Book Releases (`federalreserve.gov`) | Beige Book Format & Release Dates | `SPY` / `^VIX` / `^IRX` Available? | Usable in Frozen Pipeline? |
| :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: |
| **1970–1989** (40–55y back) | 8–12 PDFs/yr (`gbpt1`) | Scanned legacy PDFs (embedded OCR; 3k–7k chars on sample pages, variable table/scan noise) | Yes (pre-digital scans) | **HTTP 404** (no official HTML/PDF archive on `federalreserve.gov`) | Not available on `federalreserve.gov` | **No** (`SPY` & `^VIX` do not exist) | **No** — excluded (missing `SPY`, `^VIX`, and official electronic Beige Books) |
| **1990–1992** (33–35y back) | 8 PDFs/yr (`gbpt1`, `alpha=0.80`) | Clean text-layer PDFs (`1992` becomes public in `1997`) | No (clean text layer in `1992`) | **HTTP 404** on `federalreserve.gov` | Not available on `federalreserve.gov` | **No `SPY`** (`SPY` starts 1993-01-29; `^VIX`/`^IRX` exist) | **Greenbooks 1992 usable** as 5-year-lagged retrieval corpus (public `1997+`, post-pub `SPY` outcome exists; meeting-week `contemp` SPY absent for 1992 — flagged explicitly!) |
| **1993–1995** (30–32y back) | 8 PDFs/yr (`gbpt1`, `alpha=0.80–0.81`) | Clean text-layer PDFs (public `1998–2000`) | No | **HTTP 404** on `federalreserve.gov` | Not available on `federalreserve.gov` | **Yes** (all 3 series available after `1993-01-29`) | **Greenbooks 1993–1995 usable** as 5-year-lagged retrieval corpus (public `1998–2000`); Beige Books unavailable |
| **1996** (Partial web start) | 8 PDFs/yr (`gbpt1`, `alpha=0.78`) | Clean text-layer PDFs (public `2001`) | No | **Partial year (2 releases only: Oct 30, Dec 4, 1996)** | Early HTML (`fomc/beigebook/1996/`) | **Yes** | **Greenbooks 1996 usable**; Beige Books excluded as incomplete partial year (2/8 releases) |
| **1997–2005** (Electronic Era I — 20–29y back) | 8 PDFs/yr (`gbpt1`, `alpha=0.79–0.81`) | Clean text-layer PDFs (`1997–2005` meetings $\rightarrow$ `2002–2010` public) | No | **Complete electronic archive (7–8/yr; 71–72 releases)** | Structured HTML (`fomc/beigebook/YYYY/YYYYMMDD/default.htm`) with exact `YYYYMMDD` dates | **Yes** (100% `SPY`, `^VIX`, `^IRX` alignment) | **Yes — INCLUDED in Frozen 29-Year Electronic Era (`v1`)** |
| **2006–2010** (Electronic Era II — GFC / Greenbook $\rightarrow$ Tealbook transition) | 8 PDFs/yr (`gbpt1` through Apr 2010, `tealbooka` from Jun 2010) | Clean native PDFs (`2011–2015` public) | No | **Complete (8/yr = 40 releases)** | Structured HTML (+ PDF from 2010) with exact `YYYYMMDD` dates | **Yes** | **Yes — INCLUDED in 20y & 29y Windows** |
| **2011–2020** (Tealbook A Era — ZLB, Taper, COVID) | 8 PDFs/yr (`tealbooka`, 80 PDFs) | Clean native PDFs (`2016–2025` public) | No | **Complete (8/yr = 80 releases)** | Modern HTML + PDF (`BeigeBook_YYYYMMDD.pdf`) | **Yes** | **Yes — INCLUDED in 20y & 29y Windows** |
| **2021–2025** (Post-COVID / Held-Out Test Era) | **Embargoed** (2021+ Tealbook A not yet public under 5-year lag) | Confidential until `2026–2030` | n/a | **Complete (8/yr = 40 releases)** | Modern HTML + PDF (`beigebookYYYYMM-summary.htm`) | **Yes** | **Yes — FROZEN HELD-OUT TEST WINDOW (`n = 40`)** |

---

## 3. Label-Free Coverage Expansion Decision & Stopping Criterion

### Expansion Ladder Evaluated
1. **Original Repo Window (`4y`: 2022–2025 Beige Books, `n=32`, held-out test `n=16` with only 2 Down):** Objectively underpowered (Sharpe SE $\approx 0.707$, 80%-power MDE $\approx 1.98$; only 16 training/dev events and 16 test events).
2. **Intermediate Modern Window (`20y`: 2006–2025 Beige Books, `n=160`, Train `96` / Dev `24` / Held-Out Test `40`):** Fixes held-out class balance (`16 Flat, 15 Up, 9 Down`) and provides 96 training cycles.
3. **Full Electronic Era (`29y`: 1997–2025 Beige Books + `1993–2020` Greenbooks $\rightarrow$ `1998–2025` public releases, `~231` Beige Books + `224` Greenbooks = `~455` official Fed documents; Train `1997–2017` `~167` / Dev `2018–2020` `24` / Held-Out Test `2021–2025` `40`):**
   - *Note on `1992` Greenbooks:* Although 1992 Greenbooks are text-extractable (`alpha=0.80`), `SPY` did not exist in 1992 so their contemporaneous 1992 meeting-week `contemp_5d_return` cannot be computed without fabricating or substituting `^GSPC`. Starting Greenbooks at **`1993`** (`1993-02-03` meeting is strictly after `SPY` inception `1993-01-29`!) guarantees **100% authentic `SPY` alignment for EVERY SINGLE contemporaneous AND post-publication outcome window (`224/224` Greenbooks, `1993–2020`)**!
   - *Note on `1997` Beige Books:* Because `1993` Greenbooks become public in `1998` (`1993 + 5y`), the first Beige Book queries with eligible 5-year-lagged `1993+` Greenbooks begin in **`1998`** (`1998–2025` = **28 complete years**, `~223` Beige Books, `224` Greenbooks, `100%` native `SPY`, `100%` non-empty time-gated retrieval for every single Beige Book query!!).
4. **40y / 50y (`1975–1996`):** **STOP — objectively blocked** by three hard label-free constraints: (i) `SPY` did not exist prior to `1993-01-29`; (ii) `^VIX` did not exist prior to `1990-01-02`; (iii) electronic `federalreserve.gov` Beige Books return HTTP 404 prior to Oct 1996.

### Frozen Window Decision (Locked Strictly Label-Free Before Scoring Held-Out Test)
- **Frozen Primary Expanded Window (`data/processed/v1/`, `coverage_era = electronic_spy_28y`):**
  - **Greenbooks / Tealbook A:** `1993–2020` FOMC meetings (`224` official PDFs $\rightarrow$ `1998–2025` public releases, 100% authentic `SPY` contemporaneous & post-release returns!).
  - **Beige Books:** `1998–2025` public releases (`28` complete calendar years, `~223–224` official HTML/PDF releases, every single query guaranteed to have eligible time-gated `1993+` Greenbooks after `1998-02-12`!).
  - **Chronological 3-Way Split (never moving held-out test!):**
    - **Train (`1998–2017`)**: `~159–160` Beige Books (all paired with contemporaneous FOMC Greenbooks!)
    - **Gap 1**: `41 days` (Dec 2017 outcome end $\rightarrow$ Jan 2018 Dev start)
    - **Development (`2018–2020`)**: `24` Beige Books (all paired with contemporaneous Greenbooks)
    - **Gap 2**: `34 days` (Dec 2020 outcome end $\rightarrow$ Jan 2021 Test start)
    - **Held-Out Test (`2021–2025`)**: **`40` Beige Books** (identical untouched 5-year held-out test set across BOTH the 20y and 28y windows, plus exact side-by-side comparison with the original 4y `2022–2025` `n=16` window!).
