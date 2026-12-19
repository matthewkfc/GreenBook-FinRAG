# Data Dictionary (`GreenBook-FinRAG`, Schema `v1.0.0`)

Machine-readable specification: [`data/data_dictionary.yaml`](data_dictionary.yaml)
Versioned dataset artifact: `data/processed/v1/processed_dataset.csv`
Cleaning pipeline version: `v1.0.1` (`src/data_cleaning.py`), validated loudly by `src/validate_data.py` (`v1.0.1` adds label-free fixes discovered during Part C.1/C.2 audit: 1998–2002 dual-date release-date parsing, legacy unclosed `<p>` HTML handling, and Tealbook A vertical margin-tab stripping).
Coverage window: **`electronic_spy_28y_1998_2025`** (`1993–2020` Greenbook/Tealbook A meetings $\rightarrow$ `1998–2025` public releases; `1998–2025` Beige Books; `100%` native `SPY`/`^VIX`/`^IRX`).

---

## Core Policies (Frozen Strictly Label-Free)

1. **Missing-Label Policy:** **Fail loudly; zero silent drops.** Any row lacking a valid `SPY` open-to-open return or ternary label causes `src/validate_data.py` to raise immediately.
2. **Outlier Policy:** **No winsorization or clipping** of realized market returns (`forward_return`), because clipping real equity tail events (e.g., 2008 GFC, March 2020 COVID) biases Sharpe ratios. Moves with `|forward_return| > 5%` are flagged transparently in `is_return_outlier_5pct` and listed in [`data/DATA_QUALITY_REPORT.md`](DATA_QUALITY_REPORT.md).
3. **Deduplication Policy:** Exact deduplication on `(source, meeting_date, text_sha256)` plus uniqueness assertion on `doc_id`.
4. **Temporal Gating Contract:** Every retrieved `greenbook` / `tealbook_a` document must satisfy `public_release_date < query_date` **AND** `outcome_end < query_date` (where `public_release_date >= meeting_date + 5 calendar years`). Every retrieved `beige_book` (Source Swap) must satisfy `public_release_date < query_date` **AND** `outcome_end < query_date`.

---

## Field Specification

| Field | Type | Units | Source | Allowed Values / Nullable | Validation Rule & Transformation | Coverage Era |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `doc_id` | string | ID | Derived | `^(GB\|BB)_YYYY_MM_DD$` (not null) | Unique key; parsed from Fed archive filename | All |
| `source` | string | category | `federalreserve.gov` | `greenbook`, `tealbook_a`, `beige_book` (not null) | `gbpt1` $\rightarrow$ `greenbook`; `tealbooka` $\rightarrow$ `tealbook_a` | `gb`: 1993–2010; `tb`: 2010–2020; `bb`: 1998–2025 |
| `meeting_date` | date | ISO-8601 | `federalreserve.gov` | `1993-01-29..2025-12-31` (not null) | FOMC meeting date (GB/TB) or release date (BB) | All |
| `public_release_date` | date | ISO-8601 | Fed 5-yr embargo | `1998-01-01..2025-12-31` (not null) | GB/TB: `>= meeting_date + 5y`; BB: `= meeting_date` | All |
| `outcome_start` | date | ISO-8601 | `yfinance` (`SPY`) | NYSE trading date (not null) | First open strictly after `public_release_date` (`T+1`) | All |
| `outcome_end` | date | ISO-8601 | `yfinance` (`SPY`) | NYSE trading date (not null) | 5 trading days after `outcome_start` (`T+6` Open) | All |
| `text` | string | UTF-8 text | `federalreserve.gov` | `>= 180` chars, `alpha >= 0.55` (not null) | NFKC, hyphen rejoin, header/footer/boilerplate strip, sentence-boundary truncate `<= 4,000` chars | All |
| `label` | string | class | Derived | `Up`, `Down`, `Flat` (not null) | `Up > +1.0%`, `Down < -1.0%`, else `Flat` on `forward_return` | All |
| `forward_return` | float64 | decimal | `yfinance` (`SPY`) | Finite in `(-0.5, 0.5)` (not null) | `Open_{T+6} / Open_{T+1} - 1` (unclipped, auto-adjusted) | All |
| `hist_return_close_to_close` | float64 | decimal | `yfinance` (`SPY`) | Finite float (not null) | `Close_T / Close_{T-5} - 1`, strictly `<= public_release_date` | All |
| `hist_return_open_to_open` | float64 | decimal | `yfinance` (`SPY`) | Finite float (not null) | `Open_T / Open_{T-5} - 1` (matches target open-to-open window) | All |
| `release_timestamp_granularity` | string | enum | Fed schedule | `date_with_1400_ET_schedule`, `calendar_date_only` | Beige Books publish at 14:00 ET; Greenbooks at date level | All |
| `split` | string | enum | Protocol | `train`, `dev`, `test`, `corpus_pool` (not null) | BB: `train` (1998–2017), `dev` (2018–2020), `test` (2021–2025), gaps > 30d; GB/TB: `corpus_pool` | All |
| `text_sha256` | string | 64-hex | Derived | `^[0-9a-f]{64}$` (not null) | SHA-256 of cleaned UTF-8 `text`; dedup key | All |
| `pdf_sha256` | string | 64-hex | Raw PDF | 64-hex or empty (nullable for HTML-only BB) | SHA-256 of raw downloaded PDF bytes in `data/raw/` | All GB/TB; PDF BB |
| `html_sha256` | string | 64-hex | Raw HTML | 64-hex or empty (nullable for PDF-only GB/TB) | SHA-256 of raw downloaded HTML bytes in `data/raw/` | HTML BB (1998–2025) |
| `extraction_method` | string | enum | `data_cleaning.py` | Recorded parser ID (not null) | Exact PDF/HTML parser branch used | All |
| `cleaning_version` | string | semver | `data_cleaning.py` | `v1.0.1` (not null) | Stamped frozen ruleset version | All |
| `source_url` | string | HTTPS URL | `federalreserve.gov` | `https://www.federalreserve.gov/...` (not null) | Verbatim download URL | All |
| `fetch_timestamp` | datetime | UTC ISO | `data_cleaning.py` | Valid UTC ISO-8601 (not null) | Exact fetch timestamp logged in `data/raw/` manifest | All |
| `coverage_era` | string | era enum | `COVERAGE_AVAILABILITY.md` | `era1`..`era5` (not null) | Era classification by `meeting_date` calendar year | All |
| `contemp_outcome_start` / `end` | date | ISO-8601 | `yfinance` (`SPY`) | NYSE dates (not null) | Meeting-week `T+1`..`T+6` Open (closed 5y before GB public release) | All (`1993+` SPY) |
| `contemp_5d_return` / `contemp_label` | float / str | decimal / class | `yfinance` (`SPY`) | Finite / `Up,Down,Flat` (not null) | True contemporaneous FOMC-cycle SPY return & label | All (`1993+` SPY) |
| `paired_doc_id` | string | ID | Calendar match | `GB_/BB_` ID or empty (nullable) | Same FOMC cycle pair (3–32d between BB and FOMC meeting) | 1998–2020 pairs |
| `policy_regime`, `irx_level`, `irx_chg_90d` | str / float | enum / pp | `yfinance` (`^IRX`) | `Hiking`, `Cutting`, `Holding` (not null) | Trailing 90d `^IRX` yield change (`> +0.25` Hiking, `< -0.25` Cutting) | All |
| `vix_level`, `prior_20d_vol`, `prior_20d_ret` | float64 | idx / dec | `yfinance` (`^VIX`, `SPY`) | Finite floats (not null) | Strictly pre-query market stress & trailing return/vol | All |
| `release_day_ret_oc/cc`, `overnight_gap_ret`, `abnormal_volume_T`, `abnormal_intraday_vol_T` | float64 | dec / ratio | `yfinance` (`SPY`) | Finite floats (not null) | Event-study release-day absorption & volume/volatility ratios | All |
| `is_return_outlier_5pct` | bool | flag | Derived | `True`, `False` (not null) | `abs(forward_return) > 0.05` transparent outlier flag | All |
