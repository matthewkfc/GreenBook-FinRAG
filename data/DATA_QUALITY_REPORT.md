# Data Quality Report (`data/processed/v1/processed_dataset.csv`)

- **Schema / Cleaning Version:** `v1.0.1`
- **Coverage Window:** `electronic_spy_28y_1998_2025`
- **Freeze Timestamp (UTC):** `2026-12-18T21:45:20.654404+00:00`
- **Git SHA:** `38f42f8a23ed3b91554e3a8cae992742b92df750`
- **Dataset SHA-256:** `25c669319c14931b5c71466fa20fa88fe96fa2f46eefea86df7d39c7803d5abe`
- **Validation Status:** **PASS** (`0` missing texts, `0` missing labels, `0` duplicate `doc_id`s, `0` 5-year embargo violations, `0` duplicates dropped)
- **Split Gaps:** Train $\rightarrow$ Dev = **41 days**; Dev $\rightarrow$ Test = **34 days**

---

## 1. Corpus Overview & Text-Length Distribution

| Source | Count | Meeting Span | Public Release Span | Min Chars | Median Chars | Max Chars | Extraction Methods |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `beige_book` | 223 | 1998-01-21 to 2025-11-26 | 1998-01-21 to 2025-11-26 | 3632 | 3950 | 3999 | bs4_filtered_paragraphs (103), bs4_article_body (72), bs4_leftText (48) |
| `greenbook` | 139 | 1993-02-03 to 2010-04-28 | 1998-02-03 to 2015-04-28 | 3674 | 3905 | 3998 | pdfplumber_margin_crop (139) |
| `tealbook_a` | 85 | 2010-06-23 to 2020-12-16 | 2015-06-23 to 2025-12-16 | 3108 | 3908 | 3996 | pdfplumber_margin_crop (85) |

## 2. Label Distribution per Chronological Split (Beige Books)

| Split | Date Span | Total | Up (>+1%) | Flat ([-1%,+1%]) | Down (<-1%) | Mean 5d Ret | Outliers (|ret|>5%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 1998-01-21 to 2017-11-29 | 159 | 44 | 76 | 39 | +0.05% | 4 |
| `dev` | 2018-01-17 to 2020-12-02 | 24 | 11 | 9 | 4 | -0.21% | 2 |
| `test` | 2021-01-13 to 2025-11-26 | 40 | 15 | 16 | 9 | +0.26% | 3 |

## 3. Coverage-Era Table

| Coverage Era | Total Docs | Greenbook | Tealbook A | Beige Book | Date Span |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `era1_gb_early_1993_1997` | 40 | 40 | 0 | 0 | 1993-02-03 to 1997-12-16 |
| `era2_gb_html_bb_1998_2005` | 127 | 64 | 0 | 63 | 1998-01-21 to 2005-12-13 |
| `era3_gfc_transition_2006_2010` | 80 | 35 | 5 | 40 | 2006-01-18 to 2010-12-14 |
| `era4_tealbook_modern_2011_2020` | 160 | 0 | 80 | 80 | 2011-01-12 to 2020-12-16 |
| `era5_heldout_postcovid_2021_2025` | 40 | 0 | 0 | 40 | 2021-01-13 to 2025-11-26 |

## 4. Row Counts per Year & Source

| Year | Greenbook | Tealbook A | Beige Book | Archive Note |
| :---: | :---: | :---: | :---: | :--- |
| 1993 | 8 | 0 | 0 | 5-year lagged Greenbooks becoming public 1998-2002 |
| 1994 | 8 | 0 | 0 | 5-year lagged Greenbooks becoming public 1998-2002 |
| 1995 | 8 | 0 | 0 | 5-year lagged Greenbooks becoming public 1998-2002 |
| 1996 | 8 | 0 | 0 | 5-year lagged Greenbooks becoming public 1998-2002 |
| 1997 | 8 | 0 | 0 | 5-year lagged Greenbooks becoming public 1998-2002 |
| 1998 | 8 | 0 | 8 |  |
| 1999 | 8 | 0 | 8 |  |
| 2000 | 8 | 0 | 8 |  |
| 2001 | 8 | 0 | 8 |  |
| 2002 | 8 | 0 | 8 |  |
| 2003 | 8 | 0 | 7 | Official Fed 2003 index table lists 7 HTML releases (Sep 2003 omitted from index) |
| 2004 | 8 | 0 | 8 |  |
| 2005 | 8 | 0 | 8 |  |
| 2006 | 8 | 0 | 8 |  |
| 2007 | 8 | 0 | 8 |  |
| 2008 | 8 | 0 | 8 |  |
| 2009 | 8 | 0 | 8 |  |
| 2010 | 3 | 5 | 8 | Greenbook Part 1 transitioned to Tealbook A in June 2010 |
| 2011 | 0 | 8 | 8 |  |
| 2012 | 0 | 8 | 8 |  |
| 2013 | 0 | 8 | 8 |  |
| 2014 | 0 | 8 | 8 |  |
| 2015 | 0 | 8 | 8 |  |
| 2016 | 0 | 8 | 8 |  |
| 2017 | 0 | 8 | 8 |  |
| 2018 | 0 | 8 | 8 |  |
| 2019 | 0 | 8 | 8 |  |
| 2020 | 0 | 8 | 8 |  |
| 2021 | 0 | 0 | 8 | 2021-2025 Tealbook A embargoed until 2026-2030 |
| 2022 | 0 | 0 | 8 | 2021-2025 Tealbook A embargoed until 2026-2030 |
| 2023 | 0 | 0 | 8 | 2021-2025 Tealbook A embargoed until 2026-2030 |
| 2024 | 0 | 0 | 8 | 2021-2025 Tealbook A embargoed until 2026-2030 |
| 2025 | 0 | 0 | 8 | 2021-2025 Tealbook A embargoed until 2026-2030 |

## 5. Transparent Outlier Audit (`|forward_return| > 5%`, Unclipped)

Total Beige Book events exceeding $\pm 5\%$ over 5 trading days: **9/223** (retained unclipped to preserve authentic tail risk in Sharpe calculations).

| doc_id | Split | Release Date | Realized 5d SPY Return | Label | Macro Context |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `BB_2001_03_07` | `train` | 2001-03-07 | -6.44% | Down | VIX=24.1, regime=Cutting |
| `BB_2002_09_11` | `train` | 2002-09-11 | -5.25% | Down | VIX=34.8, regime=Holding |
| `BB_2011_10_19` | `train` | 2011-10-19 | +5.11% | Up | VIX=34.4, regime=Holding |
| `BB_2014_10_15` | `train` | 2014-10-15 | +6.31% | Up | VIX=25.3, regime=Holding |
| `BB_2020_03_04` | `dev` | 2020-03-04 | -16.06% | Down | VIX=32.0, regime=Cutting |
| `BB_2020_09_02` | `dev` | 2020-09-02 | -5.63% | Down | VIX=26.6, regime=Holding |
| `BB_2022_01_12` | `test` | 2022-01-12 | -5.64% | Down | VIX=17.6, regime=Holding |
| `BB_2022_04_20` | `test` | 2022-04-20 | -5.85% | Down | VIX=20.3, regime=Hiking |
| `BB_2022_07_13` | `test` | 2022-07-13 | +5.50% | Up | VIX=26.8, regime=Hiking |
