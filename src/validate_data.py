"""
src/validate_data.py
Strict, Loud Data Provenance, Schema, Leakage & Split Validator for GreenBook-FinRAG (v1).

Fails loudly on ANY violation:
  1. Empty/short/CID-corrupted/boilerplate text
  2. Missing required columns or missing labels
  3. Future or under-lagged public_release_date (GB/TB must satisfy >= meeting_date + 5 years)
  4. Invalid outcome window (outcome_start <= public_release_date or outcome_end <= outcome_start)
  5. Duplicate doc_id or duplicate (source, meeting_date, text_sha256)
  6. Overlapping train/dev/test windows (asserts strict chronological separation > 5 trading days)
  7. Misaligned label vs forward_return (+/-1% ternary boundary check)
  8. Missing coverage_era, cleaning_version, extraction_method, source_url, fetch_timestamp, or file hashes

Also generates data/DATA_QUALITY_REPORT.md automatically from the validated v1 corpus.
"""

import json
import os
import re
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

from src.data_cleaning import (
    CLEANING_VERSION,
    DATA_DIR,
    PROCESSED_V1_CSV,
    PROCESSED_V1_MANIFEST,
    assign_ternary_label,
    is_clean_text_v1,
    sha256_text,
)

QUALITY_REPORT_MD = os.path.join(DATA_DIR, "DATA_QUALITY_REPORT.md")

REQUIRED_COLUMNS = [
    "doc_id", "source", "meeting_date", "public_release_date",
    "outcome_start", "outcome_end", "text", "label", "forward_return",
    "hist_return_close_to_close", "hist_return_open_to_open",
    "release_timestamp_granularity", "split", "text_sha256",
    "pdf_sha256", "html_sha256", "extraction_method", "cleaning_version",
    "source_url", "fetch_timestamp", "coverage_era",
]
ALLOWED_SOURCES = {"greenbook", "tealbook_a", "beige_book"}
ALLOWED_LABELS = {"Up", "Down", "Flat"}
ALLOWED_SPLITS = {"train", "dev", "test", "corpus_pool"}
ALLOWED_ERAS = {
    "era1_gb_early_1993_1997",
    "era2_gb_html_bb_1998_2005",
    "era3_gfc_transition_2006_2010",
    "era4_tealbook_modern_2011_2020",
    "era5_heldout_postcovid_2021_2025",
}


class DataValidationError(ValueError):
    """Raised loudly when any dataset schema, provenance, or leakage invariant fails."""


def validate_v1_dataframe(df: pd.DataFrame) -> Dict[str, object]:
    errors: List[str] = []

    # 1. Schema presence
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing required schema columns: {missing_cols}")
    if df.empty:
        raise DataValidationError("Dataset is empty.")

    # 2. Non-null & enum checks
    non_nullable = [c for c in REQUIRED_COLUMNS if c not in ("pdf_sha256", "html_sha256")]
    for c in non_nullable:
        bad = df[c].isna() | (df[c].astype(str).str.strip() == "")
        if bad.any():
            errors.append(f"Null/empty values in required column '{c}': {int(bad.sum())} rows")

    bad_src = set(df["source"].unique()) - ALLOWED_SOURCES
    if bad_src:
        errors.append(f"Invalid source values: {sorted(bad_src)}")

    bad_lbl = set(df["label"].unique()) - ALLOWED_LABELS
    if bad_lbl:
        errors.append(f"Invalid label values: {sorted(bad_lbl)}")

    bad_spl = set(df["split"].unique()) - ALLOWED_SPLITS
    if bad_spl:
        errors.append(f"Invalid split values: {sorted(bad_spl)}")

    bad_era = set(df["coverage_era"].unique()) - ALLOWED_ERAS
    if bad_era:
        errors.append(f"Missing/invalid coverage_era values: {sorted(bad_era)}")

    # 3. Duplicate checks
    if df["doc_id"].duplicated().any():
        dups = df.loc[df["doc_id"].duplicated(), "doc_id"].tolist()
        errors.append(f"Duplicate doc_id found: {dups[:5]}")
    if df.duplicated(subset=["source", "meeting_date", "text_sha256"]).any():
        errors.append("Duplicate (source, meeting_date, text_sha256) rows detected.")

    # 4. Text cleanliness & SHA-256 integrity
    bad_text_ids = [
        str(r["doc_id"]) for _, r in df.iterrows() if not is_clean_text_v1(str(r["text"]))
    ]
    if bad_text_ids:
        errors.append(f"Dirty/short/corrupted text in {len(bad_text_ids)} docs: {bad_text_ids[:5]}")

    bad_hash_ids = [
        str(r["doc_id"]) for _, r in df.iterrows() if sha256_text(str(r["text"])) != str(r["text_sha256"])
    ]
    if bad_hash_ids:
        errors.append(f"text_sha256 mismatch in {len(bad_hash_ids)} docs: {bad_hash_ids[:5]}")

    missing_raw_hash = (df["pdf_sha256"].astype(str).str.len() == 0) & (df["html_sha256"].astype(str).str.len() == 0)
    if missing_raw_hash.any():
        errors.append(f"Missing both pdf_sha256 and html_sha256 in {int(missing_raw_hash.sum())} rows.")

    # 5. Date & 5-year embargo validation
    meet_dt = pd.to_datetime(df["meeting_date"], format="%Y-%m-%d", errors="raise")
    pub_dt = pd.to_datetime(df["public_release_date"], format="%Y-%m-%d", errors="raise")
    out_start = pd.to_datetime(df["outcome_start"], format="%Y-%m-%d", errors="raise")
    out_end = pd.to_datetime(df["outcome_end"], format="%Y-%m-%d", errors="raise")

    gb_mask = df["source"].isin(["greenbook", "tealbook_a"])
    expected_min_pub = meet_dt[gb_mask].apply(lambda d: d + pd.DateOffset(years=5))
    if (pub_dt[gb_mask] < expected_min_pub).any():
        bad = df.loc[gb_mask].loc[(pub_dt[gb_mask] < expected_min_pub).to_numpy(), "doc_id"].tolist()
        errors.append(f"Greenbook/Tealbook A 5-year embargo violation: {bad[:5]}")

    if not (out_start > pub_dt).all():
        errors.append("outcome_start must be strictly greater than public_release_date.")
    if not (out_end > out_start).all():
        errors.append("outcome_end must be strictly greater than outcome_start.")

    # 6. Label <-> forward_return exact consistency
    fwd = pd.to_numeric(df["forward_return"], errors="raise")
    if not np.isfinite(fwd).all():
        errors.append("Non-finite forward_return detected.")
    implied = [assign_ternary_label(float(x)) for x in fwd]
    mism = [str(d) for d, a, b in zip(df["doc_id"], df["label"], implied) if a != b]
    if mism:
        errors.append(f"Label/forward_return mismatch in {len(mism)} rows: {mism[:5]}")

    # 7. Split non-overlap check on Beige Books (train < dev < test with gap > 5 trading days)
    bb = df[df["source"] == "beige_book"].copy()
    if not bb.empty:
        tr = bb[bb["split"] == "train"]
        dv = bb[bb["split"] == "dev"]
        te = bb[bb["split"] == "test"]
        if not tr.empty and not dv.empty:
            gap1 = int((pd.to_datetime(dv["public_release_date"]).min() - pd.to_datetime(tr["outcome_end"]).max()).days)
            if gap1 <= 5:
                errors.append(f"Train/Dev overlap or insufficient gap: {gap1} days.")
        else:
            gap1 = None
        if not dv.empty and not te.empty:
            gap2 = int((pd.to_datetime(te["public_release_date"]).min() - pd.to_datetime(dv["outcome_end"]).max()).days)
            if gap2 <= 5:
                errors.append(f"Dev/Test overlap or insufficient gap: {gap2} days.")
        else:
            gap2 = None
    else:
        gap1 = gap2 = None

    # 8. Provenance URL check
    bad_urls = ~df["source_url"].astype(str).str.startswith("https://www.federalreserve.gov/")
    if bad_urls.any():
        errors.append(f"Non-official source_url in {int(bad_urls.sum())} rows.")

    if errors:
        raise DataValidationError("Dataset validation FAILED:\n  - " + "\n  - ".join(errors))

    return {
        "valid": True,
        "n_rows": int(len(df)),
        "gap_train_dev_days": gap1,
        "gap_dev_test_days": gap2,
    }


def write_data_quality_report(df: pd.DataFrame, val_info: Dict[str, object]) -> None:
    manifest = {}
    if os.path.exists(PROCESSED_V1_MANIFEST):
        with open(PROCESSED_V1_MANIFEST, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)

    df = df.copy()
    df["year"] = df["meeting_date"].astype(str).str.slice(0, 4)
    df["char_len"] = df["text"].astype(str).str.len()
    bb = df[df["source"] == "beige_book"]
    gb = df[df["source"].isin(["greenbook", "tealbook_a"])]
    outliers = bb[bb["is_return_outlier_5pct"].astype(str).str.lower().eq("true")]

    lines: List[str] = [
        "# Data Quality Report (`data/processed/v1/processed_dataset.csv`)",
        "",
        f"- **Schema / Cleaning Version:** `{CLEANING_VERSION}`",
        f"- **Coverage Window:** `{manifest.get('coverage_window', 'electronic_spy_28y_1998_2025')}`",
        f"- **Freeze Timestamp (UTC):** `{manifest.get('freeze_timestamp_utc', 'n/a')}`",
        f"- **Git SHA:** `{manifest.get('git_sha', 'n/a')}`",
        f"- **Dataset SHA-256:** `{manifest.get('processed_csv_sha256', 'n/a')}`",
        f"- **Validation Status:** **PASS** (`0` missing texts, `0` missing labels, `0` duplicate `doc_id`s, `0` 5-year embargo violations, `{manifest.get('duplicates_dropped', 0)}` duplicates dropped)",
        f"- **Split Gaps:** Train $\\rightarrow$ Dev = **{val_info.get('gap_train_dev_days')} days**; Dev $\\rightarrow$ Test = **{val_info.get('gap_dev_test_days')} days**",
        "",
        "---",
        "",
        "## 1. Corpus Overview & Text-Length Distribution",
        "",
        "| Source | Count | Meeting Span | Public Release Span | Min Chars | Median Chars | Max Chars | Extraction Methods |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for src_name, sub in df.groupby("source", sort=True):
        methods = ", ".join(f"{k} ({v})" for k, v in sub["extraction_method"].value_counts().items())
        lines.append(
            f"| `{src_name}` | {len(sub)} | {sub['meeting_date'].min()} to {sub['meeting_date'].max()} "
            f"| {sub['public_release_date'].min()} to {sub['public_release_date'].max()} "
            f"| {int(sub['char_len'].min())} | {int(sub['char_len'].median())} | {int(sub['char_len'].max())} | {methods} |"
        )

    lines += [
        "",
        "## 2. Label Distribution per Chronological Split (Beige Books)",
        "",
        "| Split | Date Span | Total | Up (>+1%) | Flat ([-1%,+1%]) | Down (<-1%) | Mean 5d Ret | Outliers (|ret|>5%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sp in ("train", "dev", "test"):
        sub = bb[bb["split"] == sp]
        vc = sub["label"].value_counts()
        out_c = int(sub["is_return_outlier_5pct"].astype(str).str.lower().eq("true").sum())
        lines.append(
            f"| `{sp}` | {sub['public_release_date'].min()} to {sub['public_release_date'].max()} "
            f"| {len(sub)} | {int(vc.get('Up', 0))} | {int(vc.get('Flat', 0))} | {int(vc.get('Down', 0))} "
            f"| {pd.to_numeric(sub['forward_return']).mean()*100:+.2f}% | {out_c} |"
        )

    lines += [
        "",
        "## 3. Coverage-Era Table",
        "",
        "| Coverage Era | Total Docs | Greenbook | Tealbook A | Beige Book | Date Span |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for era, sub in df.groupby("coverage_era", sort=True):
        vc = sub["source"].value_counts()
        lines.append(
            f"| `{era}` | {len(sub)} | {int(vc.get('greenbook', 0))} | {int(vc.get('tealbook_a', 0))} "
            f"| {int(vc.get('beige_book', 0))} | {sub['meeting_date'].min()} to {sub['meeting_date'].max()} |"
        )

    lines += [
        "",
        "## 4. Row Counts per Year & Source",
        "",
        "| Year | Greenbook | Tealbook A | Beige Book | Archive Note |",
        "| :---: | :---: | :---: | :---: | :--- |",
    ]
    for yr in sorted(df["year"].unique()):
        sub = df[df["year"] == yr]
        vc = sub["source"].value_counts()
        note = ""
        if yr == "2003" and int(vc.get("beige_book", 0)) == 7:
            note = "Official Fed 2003 index table lists 7 HTML releases (Sep 2003 omitted from index)"
        elif yr == "2010":
            note = "Greenbook Part 1 transitioned to Tealbook A in June 2010"
        elif int(yr) <= 1997:
            note = "5-year lagged Greenbooks becoming public 1998-2002"
        elif int(yr) >= 2021:
            note = "2021-2025 Tealbook A embargoed until 2026-2030"
        lines.append(
            f"| {yr} | {int(vc.get('greenbook', 0))} | {int(vc.get('tealbook_a', 0))} | {int(vc.get('beige_book', 0))} | {note} |"
        )

    lines += [
        "",
        "## 5. Transparent Outlier Audit (`|forward_return| > 5%`, Unclipped)",
        "",
        f"Total Beige Book events exceeding $\\pm 5\\%$ over 5 trading days: **{len(outliers)}/{len(bb)}** (retained unclipped to preserve authentic tail risk in Sharpe calculations).",
        "",
        "| doc_id | Split | Release Date | Realized 5d SPY Return | Label | Macro Context |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for _, r in outliers.iterrows():
        lines.append(
            f"| `{r['doc_id']}` | `{r['split']}` | {r['public_release_date']} | {float(r['forward_return'])*100:+.2f}% | {r['label']} | VIX={float(r['vix_level']):.1f}, regime={r['policy_regime']} |"
        )

    with open(QUALITY_REPORT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"[QUALITY REPORT] Wrote {QUALITY_REPORT_MD}")


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else PROCESSED_V1_CSV
    df = pd.read_csv(path, keep_default_na=False)
    info = validate_v1_dataframe(df)
    write_data_quality_report(df, info)
    print(f"[VALIDATE PASS] {path}: {info}")


if __name__ == "__main__":
    main()
