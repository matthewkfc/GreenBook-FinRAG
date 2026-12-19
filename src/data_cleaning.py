"""
src/data_cleaning.py
Versioned, Staged Data Ingestion & Cleaning Pipeline (v1.0.0) for GreenBook-FinRAG.

Stages:
  1. Raw Ingest (`data/raw/`): Fetches official Federal Reserve Greenbook Part 1 (1993-2010),
     Tealbook A (2010-2020), and Beige Book (1998-2025) raw PDF/HTML artifacts once, logging
     `source_url`, `fetch_timestamp`, and raw `pdf_sha256` / `html_sha256`.
  2. Extraction & Normalization (`data/interim/extracted_documents.csv`): Extracts narrative text
     with explicit `extraction_method`, applies Unicode NFKC, rejoins PDF syllable hyphenations,
     strips running headers/footers/page numbers/classification stamps/HTML nav boilerplate, and
     truncates cleanly on a sentence boundary (<= 4,000 chars).
  3. Alignment, Dedup & Versioning (`data/processed/v1/`): Aligns to auto-adjusted `SPY`, `^IRX`,
     and `^VIX` from Yahoo Finance, deduplicates on `(source, meeting_date, text_sha256)`, enforces
     a loud missing-label policy (zero silent drops), flags `|forward_return| > 5%` outliers without
     clipping real returns, assigns chronological splits (`train`/`dev`/`test`/`corpus_pool`), and
     writes `processed_dataset.csv`, `event_study_panel.csv`, and `manifest.json`.

Never overwrites legacy `data/processed_dataset.csv`.
"""

import concurrent.futures
from datetime import datetime, timezone
import hashlib
import io
import json
import os
import re
import subprocess
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pdfplumber
import requests
import yfinance as yf
from bs4 import BeautifulSoup

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
INTERIM_DIR = os.path.join(DATA_DIR, "interim")
PROCESSED_V1_DIR = os.path.join(DATA_DIR, "processed", "v1")

RAW_MANIFEST_PATH = os.path.join(RAW_DIR, "raw_ingest_manifest.json")
INTERIM_CSV_PATH = os.path.join(INTERIM_DIR, "extracted_documents.csv")
PROCESSED_V1_CSV = os.path.join(PROCESSED_V1_DIR, "processed_dataset.csv")
EVENT_STUDY_V1_CSV = os.path.join(PROCESSED_V1_DIR, "event_study_panel.csv")
PROCESSED_V1_MANIFEST = os.path.join(PROCESSED_V1_DIR, "manifest.json")

CLEANING_VERSION = "v1.0.1"
SCHEMA_VERSION = "1.0.0"
COVERAGE_WINDOW_ID = "electronic_spy_28y_1998_2025"

# Frozen 28-year electronic SPY coverage window (decided strictly label-free in COVERAGE_AVAILABILITY.md)
GB_START_YEAR = 1993   # First FOMC meeting 1993-02-03 is strictly after SPY inception (1993-01-29)
GB_END_YEAR = 2020     # 224 Greenbooks/Tealbook A -> public 1998-2025
BB_START_YEAR = 1998   # 28 complete calendar years matching 1993+ 5-year-lagged Greenbooks
BB_END_YEAR = 2025     # ~223 Beige Books

# Frozen chronological 3-way split boundaries (identical Test 2021-2025 across 20y & 28y windows)
TRAIN_BEFORE = "2018-01-01"
DEV_BEFORE = "2021-01-01"

UP_THRESHOLD = 0.01
DOWN_THRESHOLD = -0.01
FORWARD_HORIZON_DAYS = 5
MIN_VALID_TEXT_CHARS = 180
MAX_CLEAN_CHARS = 4000

FED_BASE_URL = "https://www.federalreserve.gov"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Academic-NLP-Research-GreenBook-FinRAG-v1)"}


# ---------------------------------------------------------------------------
# Pure normalization & cleaning functions (unit-tested in tests/test_data_cleaning.py)
# ---------------------------------------------------------------------------

RUNNING_HEADER_PATTERNS = [
    re.compile(r"\bClass\s+II\s+FOMC\s*[-–—]?\s*Restricted\s*\(FR\)", re.IGNORECASE),
    re.compile(r"\bConfidential\s*\(FR\)\s*Class\s+II\s+FOMC", re.IGNORECASE),
    re.compile(r"\bStrictly\s+Confidential\s*\(FR\)", re.IGNORECASE),
    re.compile(r"\bAuthorized\s+for\s+public\s+release\b.*?(?=\.|$)", re.IGNORECASE),
    re.compile(r"\bPart\s+[I1]+\s*:\s*Summary\s+and\s+Outlook,?\s+[A-Z][a-z]+\s+\d{1,2},\s+\d{4}", re.IGNORECASE),
    re.compile(r"\b(?:I|II|III|IV)\s*-\s*\d{1,2}\b"),  # Greenbook running section page numbers like "I-2", "I-14"
    re.compile(r"\bPage\s+\d+\s+of\s+\d+\b", re.IGNORECASE),
]

BB_BOILERPLATE_MARKERS = (
    "skip to content",
    "districts boston new york",
    "full report",
    "last update:",
    "board of governors of the federal reserve system",
    "accessibility",
    "official websites use .gov",
    "return to top",
    "for immediate release",
    "note: this report was prepared at the federal reserve bank",
    "beige book archive",
    "home |",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_fed_text_v1(raw_text: str) -> str:
    """
    Cleaning v1.0.0 text normalizer:
      1. Unicode NFKC compatibility normalization (normalizes ligatures & compatibility glyphs).
      2. Rejoins PDF line-wrap syllable hyphenations (`manufac-\\nturing` -> `manufacturing`)
         while preserving true hyphenated compounds (`near-term`, `non-auto`).
      3. Normalizes smart quotes, dashes, bullets, and non-breaking spaces.
      4. Strips FOMC classification stamps, running headers, and Roman-numeral page numbers (`I-2`).
      5. Collapses all whitespace cleanly.
    """
    text = unicodedata.normalize("NFKC", str(raw_text))
    text = re.sub(r"([a-z])-\s*\n\s*([a-z])", r"\1\2", text)
    replacements = {
        "\uf0b7": " ",
        "■": " ",
        "•": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2013": " - ",
        "\u2014": " - ",
        "\u00a0": " ",
    }
    for src_ch, dst_ch in replacements.items():
        text = text.replace(src_ch, dst_ch)
    for pat in RUNNING_HEADER_PATTERNS:
        text = pat.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate_sentence_boundary(text: str, max_chars: int = MAX_CLEAN_CHARS) -> str:
    """Truncates text to <= max_chars strictly on a sentence boundary (falling back to word boundary)."""
    if len(text) <= max_chars:
        return text
    window = text[:max_chars]
    last_period = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
    if last_period >= int(max_chars * 0.70):
        return window[: last_period + 1].strip()
    if window.endswith("."):
        return window.strip()
    last_space = window.rfind(" ")
    return window[:last_space].strip() if last_space > 0 else window.strip()


def is_bb_boilerplate(paragraph: str) -> bool:
    low = paragraph.lower().strip()
    if any(m in low for m in BB_BOILERPLATE_MARKERS):
        return True
    if (
        (low.startswith("prepared at the federal reserve bank") or low.startswith("this report was prepared at the federal reserve bank"))
        and len(paragraph) < 460
    ):
        return True
    return False


def is_clean_text_v1(text: Optional[str], min_chars: int = MIN_VALID_TEXT_CHARS) -> bool:
    if not text or len(text.strip()) < min_chars:
        return False
    if "(cid:" in text or "â\x80" in text:
        return False
    if "Official websites use .gov" in text:
        return False
    alpha_ratio = sum(ch.isalpha() for ch in text) / max(len(text), 1)
    return alpha_ratio >= 0.55


def assign_coverage_era(meeting_date: str) -> str:
    yr = int(str(meeting_date)[:4])
    if yr <= 1997:
        return "era1_gb_early_1993_1997"
    if yr <= 2005:
        return "era2_gb_html_bb_1998_2005"
    if yr <= 2010:
        return "era3_gfc_transition_2006_2010"
    if yr <= 2020:
        return "era4_tealbook_modern_2011_2020"
    return "era5_heldout_postcovid_2021_2025"


def assign_split(source: str, public_release_date: str) -> str:
    if source in ("greenbook", "tealbook_a"):
        return "corpus_pool"
    dt = pd.Timestamp(public_release_date)
    if dt < pd.Timestamp(TRAIN_BEFORE):
        return "train"
    if dt < pd.Timestamp(DEV_BEFORE):
        return "dev"
    return "test"


def assign_ternary_label(ret: float, up: float = UP_THRESHOLD, down: float = DOWN_THRESHOLD) -> str:
    if ret > up:
        return "Up"
    if ret < down:
        return "Down"
    return "Flat"


def assign_policy_regime(irx_chg_90d: float) -> str:
    if irx_chg_90d > 0.25:
        return "Hiking"
    if irx_chg_90d < -0.25:
        return "Cutting"
    return "Holding"


def deduplicate_documents(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Deduplicates strictly on (source, meeting_date, text_sha256), returning (cleaned_df, n_dropped)."""
    before = len(df)
    deduped = df.drop_duplicates(subset=["source", "meeting_date", "text_sha256"], keep="first").reset_index(drop=True)
    return deduped, int(before - len(deduped))


# ---------------------------------------------------------------------------
# Stage 1 & 2: Raw Fetch + Extraction with Provenance
# ---------------------------------------------------------------------------

def _abs_fed_url(href: str) -> str:
    return href if href.startswith("http") else f"{FED_BASE_URL}{href}"


def discover_catalog_28y(
    gb_years: range = range(GB_START_YEAR, GB_END_YEAR + 1),
    bb_years: range = range(BB_START_YEAR, BB_END_YEAR + 1),
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    gb_catalog: List[Dict[str, str]] = []
    seen_gb = set()
    for yr in gb_years:
        url = f"{FED_BASE_URL}/monetarypolicy/fomchistorical{yr}.htm"
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=20)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            m = re.search(r"fomc(\d{8})(tealbooka|gbpt1)", href, re.IGNORECASE)
            if m and href.lower().endswith(".pdf"):
                ds, kind = m.group(1), m.group(2).lower()
                doc_id = f"GB_{ds[:4]}_{ds[4:6]}_{ds[6:8]}"
                if doc_id not in seen_gb:
                    seen_gb.add(doc_id)
                    gb_catalog.append(
                        {
                            "doc_id": doc_id,
                            "source": "tealbook_a" if kind == "tealbooka" else "greenbook",
                            "meeting_date": f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}",
                            "pdf_url": _abs_fed_url(href),
                            "html_url": "",
                        }
                    )

    bb_catalog: List[Dict[str, str]] = []
    seen_bb = set()
    for yr in bb_years:
        url = f"{FED_BASE_URL}/monetarypolicy/beigebook{yr}.htm"
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=20)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tr in soup.find_all("tr"):
            links = [a["href"] for a in tr.find_all("a", href=True)]
            html_links = [l for l in links if l.lower().endswith(".htm")]
            pdf_links = [l for l in links if l.lower().endswith(".pdf")]
            if not html_links and not pdf_links:
                continue
            ds = None
            # Prefer explicit Beige Book release date (never the FOMC meeting date prefix in
            # 1998-2002 filenames like `fomc19980204beige19980121.pdf`).
            for cand in html_links + pdf_links:
                m_beige = re.search(r"beige(?:book)?[_/]?((?:19|20)\d{6})", cand, re.IGNORECASE)
                if m_beige:
                    ds = m_beige.group(1)
                    break
            if not ds:
                for cand in html_links + pdf_links:
                    matches = re.findall(r"((?:19|20)\d{6})", cand)
                    if matches:
                        # If multiple dates appear (e.g. fomcYYYYMMDD...YYYYMMDD), the release date is last
                        ds = matches[-1]
                        break
            if not ds:
                continue
            doc_id = f"BB_{ds[:4]}_{ds[4:6]}_{ds[6:8]}"
            if doc_id not in seen_bb:
                seen_bb.add(doc_id)
                bb_catalog.append(
                    {
                        "doc_id": doc_id,
                        "source": "beige_book",
                        "meeting_date": f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}",
                        "html_url": _abs_fed_url(html_links[0]) if html_links else "",
                        "pdf_url": _abs_fed_url(pdf_links[0]) if pdf_links else "",
                    }
                )

    gb_catalog.sort(key=lambda x: x["meeting_date"])
    bb_catalog.sort(key=lambda x: x["meeting_date"])
    return gb_catalog, bb_catalog


def _fetch_or_load_raw(url: str, local_path: str, timeout: int = 40) -> Tuple[bytes, str]:
    """Downloads raw artifact once into data/raw/ and returns (bytes, fetch_timestamp_utc)."""
    meta_path = local_path + ".meta.json"
    if os.path.exists(local_path) and os.path.exists(meta_path):
        with open(local_path, "rb") as fh:
            raw = fh.read()
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        return raw, meta["fetch_timestamp"]

    resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
    resp.raise_for_status()
    raw = resp.content
    ts = datetime.now(timezone.utc).isoformat()
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    with open(local_path, "wb") as fh:
        fh.write(raw)
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump({"source_url": url, "fetch_timestamp": ts, "sha256": sha256_bytes(raw), "bytes": len(raw)}, mf, indent=2)
    return raw, ts


def extract_greenbook_from_bytes(pdf_bytes: bytes) -> Tuple[Optional[str], str]:
    """Extracts narrative Domestic Developments / Outlook text from Greenbook/Tealbook A PDF bytes."""
    extracted: List[str] = []
    method = "pdfplumber_margin_crop"
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        start_idx = 2 if len(pdf.pages) > 3 else 0
        end_idx = min(18, len(pdf.pages))
        started = False
        for page in pdf.pages[start_idx:end_idx]:
            w, h = page.width, page.height
            bbox = (max(48, w * 0.08), max(50, h * 0.07), min(w - 55, w * 0.91), min(h - 46, h * 0.93))
            # Filter out rotated vertical margin-tab characters (e.g. Tealbook A sidebar tabs)
            upright_page = page.crop(bbox).filter(
                lambda obj: obj.get("object_type") != "char" or obj.get("upright", True)
            )
            raw_t = upright_page.extract_text() or ""
            low = raw_t.lower()
            if "intentionally blank" in low or "prefatory note" in low:
                continue
            if any(
                k in low
                for k in (
                    "domestic economic developments",
                    "domestic nonfinancial developments",
                    "domestic developments",
                    "summary and outlook",
                    "key background factors",
                    "overview",
                )
            ):
                started = True
            if started:
                cleaned = normalize_fed_text_v1(raw_t)
                if "prepared for the federal open market committee" in cleaned.lower() and len(cleaned) < 450:
                    continue
                if len(cleaned) > 150:
                    extracted.append(cleaned)
            if sum(len(c) for c in extracted) >= 4400:
                break

        if not extracted:
            method = "pdfplumber_fallback_pages"
            for page in pdf.pages[start_idx:end_idx]:
                raw_t = page.extract_text() or ""
                low = raw_t.lower()
                if "prefatory note" in low or "intentionally blank" in low or "contents" in low[:80]:
                    continue
                cleaned = normalize_fed_text_v1(raw_t)
                if len(cleaned) > 300 and "prepared for the federal open market committee" not in cleaned.lower():
                    extracted.append(cleaned)
                if sum(len(c) for c in extracted) >= 4400:
                    break

    full = truncate_sentence_boundary(" ".join(extracted), max_chars=MAX_CLEAN_CHARS)
    return (full if is_clean_text_v1(full) else None), method


def _own_paragraph_text(p_tag: Any) -> str:
    """Extracts text belonging directly to a <p> tag without duplicating nested unclosed <p> tags (1998-2002 HTML)."""
    parts: List[str] = []
    for child in p_tag.children:
        if getattr(child, "name", None) in ("p", "table", "script", "style"):
            continue
        if hasattr(child, "get_text"):
            parts.append(child.get_text(" ", strip=True))
        else:
            parts.append(str(child))
    return normalize_fed_text_v1(" ".join(parts))


def extract_beigebook_from_html_bytes(html_bytes: bytes) -> Tuple[Optional[str], str]:
    """Extracts National Summary body from 1998-2025 Beige Book HTML bytes."""
    soup = BeautifulSoup(html_bytes, "html.parser", from_encoding="utf-8")
    if soup.find("div", id="article") is not None:
        container = soup.find("div", id="article")
        method = "bs4_article_body"
    elif soup.find("div", id="leftText") is not None:
        container = soup.find("div", id="leftText")
        method = "bs4_leftText"
    else:
        container = soup.find("main") or soup.body or soup
        method = "bs4_filtered_paragraphs"

    paragraphs: List[str] = []
    for p in container.find_all("p"):
        txt = _own_paragraph_text(p) if p.find("p") is not None else normalize_fed_text_v1(p.get_text(" ", strip=True))
        if len(txt) < 75 or is_bb_boilerplate(txt):
            continue
        paragraphs.append(txt)
        if sum(len(x) for x in paragraphs) >= 4400:
            break

    # Fallback for pages that place summary blocks in <div>/<td> without <p> tags
    if sum(len(x) for x in paragraphs) < MIN_VALID_TEXT_CHARS:
        method = "bs4_filtered_paragraphs"
        paragraphs = []
        for tag in container.find_all(["p", "div", "td"]):
            if tag.find(["p", "table"]):
                continue
            txt = normalize_fed_text_v1(tag.get_text(" ", strip=True))
            if len(txt) < 100 or is_bb_boilerplate(txt):
                continue
            paragraphs.append(txt)
            if sum(len(x) for x in paragraphs) >= 4400:
                break

    full = truncate_sentence_boundary(" ".join(paragraphs), max_chars=MAX_CLEAN_CHARS)
    return (full if is_clean_text_v1(full) else None), method


def extract_beigebook_from_pdf_bytes(pdf_bytes: bytes) -> Tuple[Optional[str], str]:
    chunks: List[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        started = False
        for page in pdf.pages[:12]:
            cropped = page.crop((45, 50, max(page.width - 45, 100), max(page.height - 45, 100)))
            raw_t = cropped.extract_text() or ""
            if "overall economic activity" in raw_t.lower() or "national summary" in raw_t.lower():
                started = True
            if started:
                cleaned = normalize_fed_text_v1(raw_t)
                if len(cleaned) > 100:
                    chunks.append(cleaned)
                if sum(len(c) for c in chunks) >= 4400:
                    break
    full = truncate_sentence_boundary(" ".join(chunks), max_chars=MAX_CLEAN_CHARS)
    return (full if is_clean_text_v1(full) else None), "pdfplumber_bb_pdf"


def ingest_and_extract_raw(max_workers: int = 8) -> pd.DataFrame:
    os.makedirs(os.path.join(RAW_DIR, "greenbooks"), exist_ok=True)
    os.makedirs(os.path.join(RAW_DIR, "beigebooks"), exist_ok=True)
    os.makedirs(INTERIM_DIR, exist_ok=True)

    gb_cat, bb_cat = discover_catalog_28y()
    print(
        f"[INGEST v1] Discovered {len(gb_cat)} Greenbook/Tealbook A PDFs ({GB_START_YEAR}-{GB_END_YEAR}) "
        f"and {len(bb_cat)} Beige Books ({BB_START_YEAR}-{BB_END_YEAR})."
    )

    def _process_gb(item: Dict[str, str]) -> Dict[str, Any]:
        raw_path = os.path.join(RAW_DIR, "greenbooks", f"{item['doc_id']}.pdf")
        pdf_bytes, ts = _fetch_or_load_raw(item["pdf_url"], raw_path)
        text, method = extract_greenbook_from_bytes(pdf_bytes)
        if not text:
            raise ValueError(f"Failed clean PDF extraction for {item['doc_id']} ({item['pdf_url']})")
        m_dt = pd.to_datetime(item["meeting_date"])
        pub_dt = m_dt + pd.DateOffset(years=5)
        return {
            "doc_id": item["doc_id"],
            "source": item["source"],
            "meeting_date": m_dt.strftime("%Y-%m-%d"),
            "public_release_date": pub_dt.strftime("%Y-%m-%d"),
            "release_timestamp_granularity": "calendar_date_only",
            "text": text,
            "text_sha256": sha256_text(text),
            "pdf_sha256": sha256_bytes(pdf_bytes),
            "html_sha256": "",
            "extraction_method": method,
            "cleaning_version": CLEANING_VERSION,
            "source_url": item["pdf_url"],
            "fetch_timestamp": ts,
            "coverage_era": assign_coverage_era(item["meeting_date"]),
        }

    def _process_bb(item: Dict[str, str]) -> Dict[str, Any]:
        html_sha, pdf_sha, used_url, ts = "", "", "", ""
        text, method = None, ""
        if item["html_url"]:
            raw_html = os.path.join(RAW_DIR, "beigebooks", f"{item['doc_id']}.htm")
            html_bytes, ts = _fetch_or_load_raw(item["html_url"], raw_html)
            html_sha = sha256_bytes(html_bytes)
            used_url = item["html_url"]
            text, method = extract_beigebook_from_html_bytes(html_bytes)
        if not text and item["pdf_url"]:
            raw_pdf = os.path.join(RAW_DIR, "beigebooks", f"{item['doc_id']}.pdf")
            pdf_bytes, ts = _fetch_or_load_raw(item["pdf_url"], raw_pdf)
            pdf_sha = sha256_bytes(pdf_bytes)
            used_url = item["pdf_url"]
            text, method = extract_beigebook_from_pdf_bytes(pdf_bytes)
        if not text:
            raise ValueError(f"Failed clean Beige Book extraction for {item['doc_id']} ({item['html_url']})")
        m_dt = pd.to_datetime(item["meeting_date"])
        return {
            "doc_id": item["doc_id"],
            "source": "beige_book",
            "meeting_date": m_dt.strftime("%Y-%m-%d"),
            "public_release_date": m_dt.strftime("%Y-%m-%d"),
            "release_timestamp_granularity": "date_with_1400_ET_schedule",
            "text": text,
            "text_sha256": sha256_text(text),
            "pdf_sha256": pdf_sha,
            "html_sha256": html_sha,
            "extraction_method": method,
            "cleaning_version": CLEANING_VERSION,
            "source_url": used_url,
            "fetch_timestamp": ts,
            "coverage_era": assign_coverage_era(item["meeting_date"]),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        gb_rows = list(ex.map(_process_gb, gb_cat))
        bb_rows = list(ex.map(_process_bb, bb_cat))

    interim_df = pd.DataFrame(
        sorted(gb_rows, key=lambda x: x["meeting_date"]) + sorted(bb_rows, key=lambda x: x["meeting_date"])
    )
    interim_df.to_csv(INTERIM_CSV_PATH, index=False)
    with open(RAW_MANIFEST_PATH, "w", encoding="utf-8") as mf:
        json.dump(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "cleaning_version": CLEANING_VERSION,
                "coverage_window": COVERAGE_WINDOW_ID,
                "greenbook_tealbook_count": len(gb_rows),
                "beige_book_count": len(bb_rows),
                "interim_csv_sha256": sha256_bytes(open(INTERIM_CSV_PATH, "rb").read()),
            },
            mf,
            indent=2,
        )
    print(f"[INTERIM v1] Extracted {len(gb_rows)} GB/TB + {len(bb_rows)} BB -> {INTERIM_CSV_PATH}")
    return interim_df


# ---------------------------------------------------------------------------
# Stage 3: Market Alignment, Pairing, Outlier Flagging, Versioning
# ---------------------------------------------------------------------------

def download_market_series(
    start_date: str = "1993-01-01", end_date: str = "2026-06-01"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    def _dl(ticker: str, cols: List[str]) -> pd.DataFrame:
        df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
        if df is None or df.empty:
            raise RuntimeError(f"yfinance returned empty data for {ticker}")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[cols].dropna()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df.sort_index()

    return _dl("SPY", ["Open", "High", "Low", "Close", "Volume"]), _dl("^IRX", ["Close"]), _dl("^VIX", ["Close"])


def _forward_open_window(spy_df: pd.DataFrame, anchor_dt: pd.Timestamp) -> Tuple[str, str, float, str]:
    td = spy_df.index
    fut = td[td > anchor_dt]
    if len(fut) <= FORWARD_HORIZON_DAYS:
        raise ValueError(f"Insufficient future SPY trading sessions after {anchor_dt.strftime('%Y-%m-%d')} (missing-label policy: fail loudly).")
    entry_dt = fut[0]
    exit_dt = fut[FORWARD_HORIZON_DAYS]
    ret = float((spy_df.loc[exit_dt, "Open"] / spy_df.loc[entry_dt, "Open"]) - 1.0)
    return entry_dt.strftime("%Y-%m-%d"), exit_dt.strftime("%Y-%m-%d"), ret, assign_ternary_label(ret)


def _pair_cycles(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["paired_doc_id"] = ""
    gb_mask = out["source"].isin(["greenbook", "tealbook_a"])
    gb_df = out[gb_mask]
    gb_dates = pd.to_datetime(gb_df["meeting_date"]).to_numpy()
    gb_ids = gb_df["doc_id"].to_numpy()

    gb_to_bb: Dict[str, str] = {}
    for idx, row in out[out["source"] == "beige_book"].iterrows():
        bb_dt = pd.to_datetime(row["public_release_date"])
        diffs = (gb_dates - bb_dt.to_datetime64()).astype("timedelta64[D]").astype(int)
        valid = np.where((diffs >= 3) & (diffs <= 32))[0]
        if len(valid) > 0:
            best = valid[np.argmin(diffs[valid])]
            gid = str(gb_ids[best])
            out.at[idx, "paired_doc_id"] = gid
            gb_to_bb[gid] = str(row["doc_id"])

    for idx, row in out[gb_mask].iterrows():
        gid = str(row["doc_id"])
        if gid in gb_to_bb:
            out.at[idx, "paired_doc_id"] = gb_to_bb[gid]
    return out


def _build_event_panel(bb_df: pd.DataFrame, spy_df: pd.DataFrame) -> pd.DataFrame:
    td = spy_df.index
    daily_ret = spy_df["Close"].pct_change()
    intraday_rng = (spy_df["High"] - spy_df["Low"]) / spy_df["Open"]
    rows = []
    for _, row in bb_df.iterrows():
        pub_dt = pd.to_datetime(row["public_release_date"])
        pos = np.where(td <= pub_dt)[0]
        if len(pos) == 0:
            continue
        t_idx = int(pos[-1])
        if t_idx < 26 or t_idx + 6 >= len(td):
            continue
        est = slice(t_idx - 25, t_idx - 5)
        m_ret = float(daily_ret.iloc[est].mean())
        m_vol = float(spy_df["Volume"].iloc[est].mean())
        m_rng = float(intraday_rng.iloc[est].mean())
        car = 0.0
        for tau in range(-5, 6):
            i = t_idx + tau
            r_t = float(daily_ret.iloc[i])
            ar_t = r_t - m_ret
            car += ar_t
            rows.append(
                {
                    "doc_id": row["doc_id"],
                    "public_release_date": row["public_release_date"],
                    "tau": tau,
                    "trade_date": td[i].strftime("%Y-%m-%d"),
                    "ret": round(r_t, 6),
                    "abnormal_ret": round(ar_t, 6),
                    "car": round(car, 6),
                    "abn_volume": round(float(spy_df["Volume"].iloc[i] / m_vol), 4) if m_vol > 0 else 1.0,
                    "abn_intraday_vol": round(float(intraday_rng.iloc[i] / m_rng), 4) if m_rng > 0 else 1.0,
                }
            )
    return pd.DataFrame(rows)


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unavailable"


def build_processed_v1(force_refetch: bool = False) -> pd.DataFrame:
    if force_refetch or not os.path.exists(INTERIM_CSV_PATH):
        interim_df = ingest_and_extract_raw()
    else:
        interim_df = pd.read_csv(INTERIM_CSV_PATH, dtype=str, keep_default_na=False)
        print(f"[INTERIM v1] Loaded {len(interim_df)} interim records from {INTERIM_CSV_PATH}")

    dedup_df, n_dups_dropped = deduplicate_documents(interim_df)
    if n_dups_dropped:
        print(f"[CLEAN v1] Dropped {n_dups_dropped} duplicate (source, meeting_date, text_sha256) rows.")

    print("[MARKET v1] Downloading SPY OHLCV, ^IRX, and ^VIX (1993-2026) via yfinance...")
    spy_df, irx_df, vix_df = download_market_series()
    td = spy_df.index
    spy_daily_ret = spy_df["Close"].pct_change()
    spy_rng = (spy_df["High"] - spy_df["Low"]) / spy_df["Open"]

    extra_rows: List[Dict[str, Any]] = []
    for _, row in dedup_df.iterrows():
        src = str(row["source"])
        pub_dt = pd.to_datetime(row["public_release_date"])
        meet_dt = pd.to_datetime(row["meeting_date"])
        is_gb = src in ("greenbook", "tealbook_a")

        prior = td[td <= pub_dt]
        if len(prior) < (FORWARD_HORIZON_DAYS + 1):
            raise ValueError(f"Insufficient prior SPY history before {row['public_release_date']} for {row['doc_id']}")
        hist_c2c = float((spy_df.loc[prior[-1], "Close"] / spy_df.loc[prior[-(FORWARD_HORIZON_DAYS + 1)], "Close"]) - 1.0)
        hist_o2o = float((spy_df.loc[prior[-1], "Open"] / spy_df.loc[prior[-(FORWARD_HORIZON_DAYS + 1)], "Open"]) - 1.0)

        out_start, out_end, fwd_ret, lbl = _forward_open_window(spy_df, pub_dt)
        if is_gb:
            c_start, c_end, c_ret, c_lbl = _forward_open_window(spy_df, meet_dt)
        else:
            c_start, c_end, c_ret, c_lbl = out_start, out_end, fwd_ret, lbl

        econ_dt = meet_dt if is_gb else pub_dt
        irx_p = irx_df.index[irx_df.index <= econ_dt]
        irx_lvl = float(irx_df.loc[irx_p[-1], "Close"])
        irx_chg = float(irx_lvl - irx_df.loc[irx_p[-91], "Close"]) if len(irx_p) >= 91 else 0.0
        pol_reg = assign_policy_regime(irx_chg)

        vix_p = vix_df.index[vix_df.index <= econ_dt]
        vix_lvl = float(vix_df.loc[vix_p[-1], "Close"])

        e_spy = td[td <= econ_dt]
        if len(e_spy) >= 21:
            p20_vol = float(spy_daily_ret.loc[e_spy[-20:]].std(ddof=1) * np.sqrt(252))
            p20_ret = float((spy_df.loc[e_spy[-1], "Close"] / spy_df.loc[e_spy[-21], "Close"]) - 1.0)
        else:
            # Early 1993-02-03 meeting is 3 trading days after SPY inception (1993-01-29)
            p20_vol = float(vix_lvl / 100.0)
            p20_ret = 0.0

        t0 = prior[-1]
        tm1 = prior[-2]
        r_oc = float((spy_df.loc[t0, "Close"] / spy_df.loc[t0, "Open"]) - 1.0)
        r_cc = float((spy_df.loc[t0, "Close"] / spy_df.loc[tm1, "Close"]) - 1.0)
        fut = td[td > pub_dt]
        ov_gap = float((spy_df.loc[fut[0], "Open"] / spy_df.loc[t0, "Close"]) - 1.0)
        base_vol = float(spy_df.loc[prior[-21:-1], "Volume"].mean()) if len(prior) >= 22 else float(spy_df.loc[t0, "Volume"])
        abn_vol = float(spy_df.loc[t0, "Volume"] / base_vol) if base_vol > 0 else 1.0
        base_rng = float(spy_rng.loc[prior[-21:-1]].mean()) if len(prior) >= 22 else float(spy_rng.loc[t0])
        abn_rng = float(spy_rng.loc[t0] / base_rng) if base_rng > 0 else 1.0

        extra_rows.append(
            {
                "outcome_start": out_start,
                "outcome_end": out_end,
                "label": lbl,
                "forward_return": round(fwd_ret, 6),
                "hist_return_close_to_close": round(hist_c2c, 6),
                "hist_return_open_to_open": round(hist_o2o, 6),
                "split": assign_split(src, str(row["public_release_date"])),
                "contemp_outcome_start": c_start,
                "contemp_outcome_end": c_end,
                "contemp_5d_return": round(c_ret, 6),
                "contemp_label": c_lbl,
                "policy_regime": pol_reg,
                "irx_level": round(irx_lvl, 4),
                "irx_chg_90d": round(irx_chg, 4),
                "vix_level": round(vix_lvl, 3),
                "prior_20d_vol": round(p20_vol, 5),
                "prior_20d_ret": round(p20_ret, 6),
                "release_day_ret_oc": round(r_oc, 6),
                "release_day_ret_cc": round(r_cc, 6),
                "overnight_gap_ret": round(ov_gap, 6),
                "abnormal_volume_T": round(abn_vol, 4),
                "abnormal_intraday_vol_T": round(abn_rng, 4),
                "is_return_outlier_5pct": bool(abs(fwd_ret) > 0.05),
            }
        )

    full_df = pd.concat([dedup_df.reset_index(drop=True), pd.DataFrame(extra_rows)], axis=1)
    full_df = _pair_cycles(full_df)

    col_order = [
        "doc_id", "source", "meeting_date", "public_release_date",
        "outcome_start", "outcome_end", "text", "label", "forward_return",
        "hist_return_close_to_close", "hist_return_open_to_open",
        "release_timestamp_granularity", "split", "text_sha256",
        "pdf_sha256", "html_sha256", "extraction_method", "cleaning_version",
        "source_url", "fetch_timestamp", "coverage_era",
        "contemp_outcome_start", "contemp_outcome_end", "contemp_5d_return", "contemp_label",
        "paired_doc_id", "policy_regime", "irx_level", "irx_chg_90d",
        "vix_level", "prior_20d_vol", "prior_20d_ret",
        "release_day_ret_oc", "release_day_ret_cc", "overnight_gap_ret",
        "abnormal_volume_T", "abnormal_intraday_vol_T", "is_return_outlier_5pct",
    ]
    full_df = full_df[col_order]

    os.makedirs(PROCESSED_V1_DIR, exist_ok=True)
    full_df.to_csv(PROCESSED_V1_CSV, index=False)

    bb_df = full_df[full_df["source"] == "beige_book"].reset_index(drop=True)
    panel_df = _build_event_panel(bb_df, spy_df)
    panel_df.to_csv(EVENT_STUDY_V1_CSV, index=False)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "cleaning_version": CLEANING_VERSION,
        "coverage_window": COVERAGE_WINDOW_ID,
        "freeze_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "total_records": int(len(full_df)),
        "by_source": full_df["source"].value_counts().to_dict(),
        "by_split": full_df["split"].value_counts().to_dict(),
        "duplicates_dropped": n_dups_dropped,
        "outliers_gt_5pct_count": int(full_df["is_return_outlier_5pct"].sum()),
        "outliers_gt_5pct_beigebook_count": int(bb_df["is_return_outlier_5pct"].sum()),
        "processed_csv_sha256": sha256_bytes(open(PROCESSED_V1_CSV, "rb").read()),
        "event_study_csv_sha256": sha256_bytes(open(EVENT_STUDY_V1_CSV, "rb").read()),
        "legacy_dataset_preserved": os.path.exists(os.path.join(DATA_DIR, "processed_dataset.csv")),
    }
    with open(PROCESSED_V1_MANIFEST, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    print(
        f"[SUCCESS v1] Wrote {len(full_df)} versioned records -> {PROCESSED_V1_CSV} "
        f"(sha256={manifest['processed_csv_sha256'][:12]}...) and {len(panel_df)} event-study rows."
    )
    return full_df


def load_v1_compat(path: str = PROCESSED_V1_CSV) -> pd.DataFrame:
    """
    Loads data/processed/v1/processed_dataset.csv and attaches legacy alias columns
    (`outcome_end_date`, `target_label`, `forward_5d_return`, `hist_return`, `source_group`)
    in memory so downstream modules work seamlessly without mutating the v1 CSV schema.
    """
    df = pd.read_csv(path, keep_default_na=False)
    # Restore numeric & bool dtypes cleanly
    num_cols = [
        "forward_return", "hist_return_close_to_close", "hist_return_open_to_open",
        "contemp_5d_return", "irx_level", "irx_chg_90d", "vix_level",
        "prior_20d_vol", "prior_20d_ret", "release_day_ret_oc", "release_day_ret_cc",
        "overnight_gap_ret", "abnormal_volume_T", "abnormal_intraday_vol_T",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="raise")
    if "is_return_outlier_5pct" in df.columns:
        df["is_return_outlier_5pct"] = df["is_return_outlier_5pct"].astype(str).str.lower().eq("true")

    # Non-destructive aliases for legacy callers
    df["source_v1"] = df["source"]
    df["source"] = df["source_v1"].map(
        {"greenbook": "Greenbook", "tealbook_a": "Greenbook", "beige_book": "BeigeBook"}
    )
    df["outcome_end_date"] = df["outcome_end"]
    df["target_label"] = df["label"]
    df["forward_5d_return"] = df["forward_return"]
    df["hist_return"] = df["hist_return_close_to_close"]
    df["contemp_outcome_end_date"] = df["contemp_outcome_end"]
    return df


if __name__ == "__main__":
    build_processed_v1(force_refetch=False)
