"""
src/data_ingestion.py
Expanded 20-Year Data Ingestion, Integrity Audit & Market Alignment Pipeline for GreenBook-FinRAG.

Owner: Matthew Cheng (Cheng Kam Fung).

Data Scope (100% Live Official Sources):
- 168 Federal Reserve Greenbook Part 1 (2000-2010) & Tealbook A (2010-2020) PDFs:
  FOMC meetings 2000-2020 -> public_release_date 2005-2025 (strict 5-calendar-year lag).
- ~160 Federal Reserve Beige Books (2006-2025 public releases, 8 per year).
- Daily SPY OHLCV + ^IRX (13-week T-bill yield) + ^VIX from Yahoo Finance (1999-2026).

TA Rules Enforced:
1. Greenbook public_release_date = meeting_date + 5 calendar years (never gated on meeting_date).
2. Market alignment enters at next-day Open (first trading day strictly after public_release_date)
   through T+6 Open (5 trading days). Beige Books publish at 2:00 PM ET on public_release_date;
   entering strictly at T+1 Open prevents intraday look-ahead while acknowledging date-level
   granularity for Greenbook releases.
3. 5-day forward SPY return determines target_label: Up (> +1%), Down (< -1%), else Flat.
4. Tracks BOTH:
   - outcome_end_date (T+6 after public_release_date): enforced by retrieval gate #2.
   - contemp_outcome_end_date / contemp_5d_return / contemp_label: SPY 5-day return immediately
     following the Greenbook's actual FOMC meeting (closed 5 years prior to public_release_date,
     so strictly observable before any post-release query while reflecting the true economic regime).
5. Pairs each 2006-2020 Beige Book with its contemporaneous FOMC Greenbook (`paired_doc_id`)
   strictly for historical information-gap analysis and chronological train-only contrastive learning.
6. Computes pre-specified event-study variables (release-day return, overnight gap, abnormal volume,
   intraday volatility) and observable pre-query macro regime (from trailing 90-day ^IRX change).
"""

import concurrent.futures
import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pdfplumber
import requests
import yfinance as yf
from bs4 import BeautifulSoup

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUTPUT_CSV_PATH = os.path.join(DATA_DIR, "processed_dataset.csv")
EVENT_STUDY_CSV_PATH = os.path.join(DATA_DIR, "event_study_panel.csv")

UP_THRESHOLD = 0.01     # +1.0%
DOWN_THRESHOLD = -0.01  # -1.0%
FORWARD_HORIZON_DAYS = 5
MIN_VALID_TEXT_CHARS = 180

GB_START_YEAR = 2000
GB_END_YEAR = 2020      # inclusive -> 2005-2025 public releases
BB_START_YEAR = 2006
BB_END_YEAR = 2025      # inclusive -> 20 years of Beige Books

FED_BASE_URL = "https://www.federalreserve.gov"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Academic-NLP-Research-GreenBook-FinRAG)"}


class LiveDataUnavailableError(RuntimeError):
    """Raised when the live Federal Reserve scrape or yfinance download cannot be completed."""


_USED_OFFLINE_FALLBACK = False


def _mark_offline_fallback() -> None:
    global _USED_OFFLINE_FALLBACK
    _USED_OFFLINE_FALLBACK = True


def normalize_fed_text(raw_text: str) -> str:
    """Normalizes PDF/HTML typography for clean NLP tokenization and RAG embedding."""
    text = raw_text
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
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate_clean_boundary(text: str, max_chars: int = 4000) -> str:
    """Truncates text up to `max_chars` strictly on a complete sentence or word boundary."""
    if len(text) <= max_chars:
        return text
    window = text[:max_chars]
    last_period = window.rfind(". ")
    if last_period >= int(max_chars * 0.75):
        return window[: last_period + 1].strip()
    last_space = window.rfind(" ")
    return window[:last_space].strip() if last_space > 0 else window.strip()


def is_clean_extracted_text(text: Optional[str], min_chars: int = MIN_VALID_TEXT_CHARS) -> bool:
    """Verifies extracted PDF/HTML text is non-empty, free of CID corruption, mojibake, and banners."""
    if not text or len(text.strip()) < min_chars:
        return False
    if "(cid:" in text or "â\x80" in text:
        return False
    if "Official websites use .gov" in text:
        return False
    alpha_ratio = sum(ch.isalpha() for ch in text) / max(len(text), 1)
    return alpha_ratio >= 0.55


def _is_bb_boilerplate(paragraph: str) -> bool:
    """Filters navigation and header/footer boilerplate from 2006-2025 Beige Book HTML."""
    low = paragraph.lower()
    bad_markers = (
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
    )
    if any(m in low for m in bad_markers):
        return True
    # Older pages sometimes open with a short disclaimer paragraph before National Summary
    if low.startswith("this report was prepared at the federal reserve bank") and len(paragraph) < 420:
        return True
    return False


def scrape_greenbook_pdf_sample(pdf_url: str, timeout: int = 40) -> Optional[str]:
    """
    Downloads an official Federal Reserve Greenbook Part 1 (2000-2010) or Tealbook A (2010-2020)
    PDF and extracts the 'Domestic Developments' / 'Domestic Economic Developments and Outlook'
    narrative via pdfplumber, cropping margin watermarks and classification headers.
    """
    try:
        response = requests.get(pdf_url, headers=HTTP_HEADERS, timeout=timeout)
        response.raise_for_status()
        if len(response.content) < 10_000:
            return None

        extracted_chunks: List[str] = []
        with pdfplumber.open(io.BytesIO(response.content)) as pdf:
            start_idx = 2 if len(pdf.pages) > 3 else 0
            end_idx = min(18, len(pdf.pages))
            started = False
            for page in pdf.pages[start_idx:end_idx]:
                # Crop headers/footers and vertical classification margins gently
                w, h = page.width, page.height
                bbox = (min(50, w * 0.08), min(58, h * 0.07), max(w - 50, w * 0.92), max(h - 48, h * 0.93))
                raw_text = (page.crop(bbox).extract_text() or "")
                low = raw_text.lower()
                if "intentionally blank" in low or "prefatory note" in low:
                    continue
                if (
                    "domestic economic developments" in low
                    or "domestic developments" in low
                    or "summary and outlook" in low
                    or "key background factors" in low
                    or "overview" in low
                ):
                    started = True
                if started:
                    cleaned = normalize_fed_text(raw_text)
                    # Skip cover-page-only text
                    if "prepared for the federal open market committee" in cleaned.lower() and len(cleaned) < 450:
                        continue
                    if len(cleaned) > 150:
                        extracted_chunks.append(cleaned)
                if sum(len(c) for c in extracted_chunks) >= 4400:
                    break

            # Fallback if heading phrase differed on an older PDF: grab first dense narrative pages
            if not extracted_chunks:
                for page in pdf.pages[start_idx:end_idx]:
                    raw_text = page.extract_text() or ""
                    low = raw_text.lower()
                    if "prefatory note" in low or "intentionally blank" in low or "contents" in low[:80]:
                        continue
                    cleaned = normalize_fed_text(raw_text)
                    if len(cleaned) > 350 and "prepared for the federal open market committee" not in cleaned.lower():
                        extracted_chunks.append(cleaned)
                    if sum(len(c) for c in extracted_chunks) >= 4400:
                        break

        full_text = truncate_clean_boundary(" ".join(extracted_chunks), max_chars=4000)
        return full_text if is_clean_extracted_text(full_text) else None
    except Exception as exc:
        print(f"[WARN] Live Greenbook PDF scrape failed for {pdf_url}: {exc}")
        return None


def scrape_beige_book_sample(
    html_url: str, pdf_url: Optional[str] = None, timeout: int = 30
) -> Optional[str]:
    """
    Extracts the National Summary narrative from a 2006-2025 Federal Reserve Beige Book release.
    Handles all three historical Fed HTML layouts (2006-2010, 2011-2016, 2017-2025) with PDF fallback.
    """
    if html_url:
        try:
            response = requests.get(html_url, headers=HTTP_HEADERS, timeout=timeout)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, "html.parser", from_encoding="utf-8")
            container = (
                soup.find("div", id="article")
                or soup.find("div", id="leftText")
                or soup.find("main")
                or soup.body
            )
            if container is not None:
                paragraphs: List[str] = []
                for p in container.find_all("p"):
                    txt = normalize_fed_text(p.get_text(" ", strip=True))
                    if len(txt) < 75 or _is_bb_boilerplate(txt):
                        continue
                    paragraphs.append(txt)
                    if sum(len(x) for x in paragraphs) >= 4400:
                        break
                html_text = truncate_clean_boundary(" ".join(paragraphs), max_chars=4000)
                if is_clean_extracted_text(html_text):
                    return html_text
        except Exception as exc:
            print(f"[INFO] Beige Book HTML fetch fallback to PDF for {html_url}: {exc}")

    if pdf_url:
        try:
            response = requests.get(pdf_url, headers=HTTP_HEADERS, timeout=timeout)
            response.raise_for_status()
            chunks: List[str] = []
            with pdfplumber.open(io.BytesIO(response.content)) as pdf:
                started = False
                for page in pdf.pages[:12]:
                    cropped = page.crop((45, 50, max(page.width - 45, 100), max(page.height - 45, 100)))
                    raw_text = cropped.extract_text() or ""
                    if "overall economic activity" in raw_text.lower() or "national summary" in raw_text.lower():
                        started = True
                    if started:
                        cleaned = normalize_fed_text(raw_text)
                        if len(cleaned) > 100:
                            chunks.append(cleaned)
                        if sum(len(c) for c in chunks) >= 4400:
                            break
            pdf_text = truncate_clean_boundary(" ".join(chunks), max_chars=4000)
            if is_clean_extracted_text(pdf_text):
                return pdf_text
        except Exception as exc:
            print(f"[WARN] Live Beige Book PDF scrape failed for {pdf_url}: {exc}")

    return None


def _abs_fed_url(href: str) -> str:
    return href if href.startswith("http") else f"{FED_BASE_URL}{href}"


def discover_live_fed_catalog(
    gb_years: range = range(GB_START_YEAR, GB_END_YEAR + 1),
    bb_years: range = range(BB_START_YEAR, BB_END_YEAR + 1),
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Crawls official Federal Reserve FOMC historical pages (2000-2020 Greenbook Part 1 &
    Tealbook A PDFs -> public_release_date 2005-2025) and Beige Book archive pages (2006-2025).
    """
    gb_catalog: List[Dict[str, str]] = []
    seen_gb_ids = set()

    for yr in gb_years:
        index_url = f"{FED_BASE_URL}/monetarypolicy/fomchistorical{yr}.htm"
        resp = requests.get(index_url, headers=HTTP_HEADERS, timeout=20)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for anchor in soup.find_all("a", href=True):
            href = anchor["href"]
            match = re.search(r"fomc(\d{8})(?:tealbooka|gbpt1)", href, re.IGNORECASE)
            if match and href.lower().endswith(".pdf"):
                ds = match.group(1)
                doc_id = f"GB_{ds[:4]}_{ds[4:6]}_{ds[6:8]}"
                if doc_id not in seen_gb_ids:
                    seen_gb_ids.add(doc_id)
                    gb_catalog.append(
                        {
                            "doc_id": doc_id,
                            "meeting_date": f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}",
                            "pdf_url": _abs_fed_url(href),
                            "doc_series": "TealbookA" if "tealbooka" in href.lower() else "GreenbookPt1",
                        }
                    )

    bb_catalog: List[Dict[str, str]] = []
    seen_bb_ids = set()

    for yr in bb_years:
        index_url = f"{FED_BASE_URL}/monetarypolicy/beigebook{yr}.htm"
        resp = requests.get(index_url, headers=HTTP_HEADERS, timeout=20)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for row in soup.find_all("tr"):
            links = [a["href"] for a in row.find_all("a", href=True)]
            html_links = [l for l in links if l.lower().endswith(".htm")]
            pdf_links = [l for l in links if l.lower().endswith(".pdf")]
            if not html_links and not pdf_links:
                continue

            # Extract exact 8-digit release date YYYYMMDD from PDF link or HTML path (2006-2010)
            ds: Optional[str] = None
            for cand in pdf_links + html_links:
                m = re.search(r"(20\d{6})", cand)
                if m:
                    ds = m.group(1)
                    break
            if not ds:
                continue

            doc_id = f"BB_{ds[:4]}_{ds[4:6]}_{ds[6:8]}"
            if doc_id not in seen_bb_ids:
                seen_bb_ids.add(doc_id)
                bb_catalog.append(
                    {
                        "doc_id": doc_id,
                        "meeting_date": f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}",
                        "html_url": _abs_fed_url(html_links[0]) if html_links else "",
                        "pdf_url": _abs_fed_url(pdf_links[0]) if pdf_links else "",
                    }
                )

    gb_catalog.sort(key=lambda x: x["meeting_date"])
    bb_catalog.sort(key=lambda x: x["meeting_date"])
    return gb_catalog, bb_catalog


def generate_fed_documents(
    try_live_scrape: bool = True,
    max_workers: int = 8,
    allow_offline_fallback: bool = False,
) -> pd.DataFrame:
    """Downloads and verifies all 2000-2020 Greenbooks/Tealbook A and 2006-2025 Beige Books."""
    if not try_live_scrape:
        raise LiveDataUnavailableError("Live scraping is required for the full 20-year corpus.")

    try:
        gb_catalog, bb_catalog = discover_live_fed_catalog()
    except Exception as exc:
        raise LiveDataUnavailableError(f"Federal Reserve catalog request failed: {exc}") from exc

    if not gb_catalog or not bb_catalog:
        raise LiveDataUnavailableError(
            f"Federal Reserve catalog empty (GB={len(gb_catalog)}, BB={len(bb_catalog)})."
        )

    print(
        f"[LIVE SCRAPE] Discovered {len(gb_catalog)} official Greenbook/Tealbook A PDFs "
        f"({GB_START_YEAR}-{GB_END_YEAR}) and {len(bb_catalog)} Beige Books ({BB_START_YEAR}-{BB_END_YEAR})."
    )

    def _fetch_gb(item: Dict[str, str]) -> Optional[Dict[str, Any]]:
        text = scrape_greenbook_pdf_sample(item["pdf_url"])
        if not text:
            return None
        m_date = pd.to_datetime(item["meeting_date"])
        pub_date = m_date + pd.DateOffset(years=5)
        return {
            "doc_id": item["doc_id"],
            "text": text,
            "meeting_date": m_date.strftime("%Y-%m-%d"),
            "public_release_date": pub_date.strftime("%Y-%m-%d"),
            "source": "Greenbook",
            "doc_series": item["doc_series"],
            "source_url": item["pdf_url"],
        }

    def _fetch_bb(item: Dict[str, str]) -> Optional[Dict[str, Any]]:
        text = scrape_beige_book_sample(item["html_url"], item.get("pdf_url"))
        if not text:
            return None
        m_date = pd.to_datetime(item["meeting_date"])
        return {
            "doc_id": item["doc_id"],
            "text": text,
            "meeting_date": m_date.strftime("%Y-%m-%d"),
            "public_release_date": m_date.strftime("%Y-%m-%d"),
            "source": "BeigeBook",
            "doc_series": "BeigeBook",
            "source_url": item["html_url"] or item["pdf_url"],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        gb_results = list(executor.map(_fetch_gb, gb_catalog))
        bb_results = list(executor.map(_fetch_bb, bb_catalog))

    missing_gb = [item["doc_id"] for item, row in zip(gb_catalog, gb_results) if row is None]
    missing_bb = [item["doc_id"] for item, row in zip(bb_catalog, bb_results) if row is None]
    gb_ok = [row for row in gb_results if row is not None]
    bb_ok = [row for row in bb_results if row is not None]

    if missing_gb or missing_bb:
        raise LiveDataUnavailableError(
            f"Live scrape incomplete: {len(gb_ok)}/{len(gb_catalog)} Greenbooks, "
            f"{len(bb_ok)}/{len(bb_catalog)} Beige Books. "
            f"Missing GB: {missing_gb or 'none'}. Missing BB: {missing_bb or 'none'}."
        )

    records = sorted(gb_ok, key=lambda x: x["meeting_date"]) + sorted(
        bb_ok, key=lambda x: x["meeting_date"]
    )
    print(
        f"[LIVE SCRAPE] Verified clean extraction for {len(gb_ok)}/{len(gb_catalog)} Greenbook/Tealbook A "
        f"PDFs and {len(bb_ok)}/{len(bb_catalog)} Beige Books."
    )
    return pd.DataFrame(records)


def download_market_data(
    start_date: str = "1999-06-01",
    end_date: str = "2026-06-01",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Downloads daily SPY OHLCV, ^IRX (13-week T-bill yield), and ^VIX via yfinance."""
    def _dl(ticker: str, cols: List[str]) -> pd.DataFrame:
        df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
        if df is None or df.empty:
            raise LiveDataUnavailableError(f"yfinance returned empty data for {ticker}.")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[cols].dropna()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df.sort_index()

    spy_df = _dl("SPY", ["Open", "High", "Low", "Close", "Volume"])
    irx_df = _dl("^IRX", ["Close"])
    vix_df = _dl("^VIX", ["Close"])
    return spy_df, irx_df, vix_df


def _assign_label(ret: float) -> str:
    if ret > UP_THRESHOLD:
        return "Up"
    if ret < DOWN_THRESHOLD:
        return "Down"
    return "Flat"


def _assign_policy_regime(irx_chg_90d: float) -> str:
    """Pre-specified observable monetary policy regime from trailing 90-day 13-week T-bill yield change."""
    if irx_chg_90d > 0.25:
        return "Hiking"
    if irx_chg_90d < -0.25:
        return "Cutting"
    return "Holding"


def _compute_forward_window(
    spy_df: pd.DataFrame, anchor_dt: pd.Timestamp
) -> Tuple[float, str, str]:
    """Computes SPY Open_{T+6} / Open_{T+1} - 1 strictly after anchor_dt."""
    trading_dates = spy_df.index
    future_dates = trading_dates[trading_dates > anchor_dt]
    if len(future_dates) > FORWARD_HORIZON_DAYS:
        entry_dt = future_dates[0]
        exit_dt = future_dates[FORWARD_HORIZON_DAYS]
        fwd_ret = float((spy_df.loc[exit_dt, "Open"] / spy_df.loc[entry_dt, "Open"]) - 1.0)
        return fwd_ret, exit_dt.strftime("%Y-%m-%d"), _assign_label(fwd_ret)
    return 0.0, (anchor_dt + pd.Timedelta(days=7)).strftime("%Y-%m-%d"), "Flat"


def pair_contemporaneous_fomc_cycles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Matches each Beige Book to its contemporaneous FOMC Greenbook (released ~7-28 days after
    the Beige Book for the same FOMC meeting). Used strictly for:
      1. Historical information-gap measurement on already-public cycles.
      2. Chronological train-only contrastive retriever training.
    Live forecasting queries never access their own contemporaneous Greenbook (blocked for 5 years).
    """
    out = df.copy()
    out["paired_doc_id"] = ""

    gb_df = out[out["source"] == "Greenbook"].copy()
    gb_dates = pd.to_datetime(gb_df["meeting_date"]).to_numpy()
    gb_ids = gb_df["doc_id"].to_numpy()

    bb_mask = out["source"] == "BeigeBook"
    gb_to_bb: Dict[str, str] = {}

    for idx, row in out[bb_mask].iterrows():
        bb_dt = pd.to_datetime(row["public_release_date"])
        # FOMC meeting typically follows the Beige Book by 10 to 21 calendar days (allow 3..32)
        diffs = (gb_dates - bb_dt.to_datetime64()).astype("timedelta64[D]").astype(int)
        valid = np.where((diffs >= 3) & (diffs <= 32))[0]
        if len(valid) > 0:
            best = valid[np.argmin(diffs[valid])]
            gb_id = str(gb_ids[best])
            out.at[idx, "paired_doc_id"] = gb_id
            gb_to_bb[gb_id] = str(row["doc_id"])

    for idx, row in out[out["source"] == "Greenbook"].iterrows():
        gid = str(row["doc_id"])
        if gid in gb_to_bb:
            out.at[idx, "paired_doc_id"] = gb_to_bb[gid]

    return out


def align_market_data_and_labels(
    docs_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    irx_df: pd.DataFrame,
    vix_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aligns every document to SPY, ^IRX, and ^VIX strictly without look-ahead bias."""
    trading_dates = spy_df.index
    spy_daily_ret = spy_df["Close"].pct_change()
    spy_intraday_range = (spy_df["High"] - spy_df["Low"]) / spy_df["Open"]

    rows_extra: List[Dict[str, Any]] = []

    for _, row in docs_df.iterrows():
        pub_dt = pd.to_datetime(row["public_release_date"])
        meet_dt = pd.to_datetime(row["meeting_date"])
        is_gb = row["source"] == "Greenbook"

        # 1. Observable pre-entry SPY returns ending on/before public_release_date
        prior_dates = trading_dates[trading_dates <= pub_dt]
        if len(prior_dates) >= (FORWARD_HORIZON_DAYS + 1):
            t_day = prior_dates[-1]
            t_m5 = prior_dates[-(FORWARD_HORIZON_DAYS + 1)]
            hist_c2c = float((spy_df.loc[t_day, "Close"] / spy_df.loc[t_m5, "Close"]) - 1.0)
            hist_o2o = float((spy_df.loc[t_day, "Open"] / spy_df.loc[t_m5, "Open"]) - 1.0)
        else:
            t_day = prior_dates[-1] if len(prior_dates) else trading_dates[0]
            hist_c2c = 0.0
            hist_o2o = 0.0

        # 2. Target 5-trading-day forward return after public_release_date (T+1 Open -> T+6 Open)
        fwd_ret, out_end_str, target_lbl = _compute_forward_window(spy_df, pub_dt)

        # 3. Contemporaneous FOMC-meeting 5-day outcome (for Greenbooks: actual meeting-week outcome,
        #    closed ~5 years prior to public_release_date; for BeigeBooks: identical to forward_5d_return)
        if is_gb:
            c_ret, c_end_str, c_lbl = _compute_forward_window(spy_df, meet_dt)
        else:
            c_ret, c_end_str, c_lbl = fwd_ret, out_end_str, target_lbl

        # 4. Observable macro regime at the document's economic reference date (meeting_date for GB,
        #    public_release_date for BB — strictly prior to any query q > public_release_date!)
        econ_dt = meet_dt if is_gb else pub_dt
        irx_prior = irx_df.index[irx_df.index <= econ_dt]
        if len(irx_prior) >= 91:
            irx_level = float(irx_df.loc[irx_prior[-1], "Close"])
            irx_chg_90d = float(irx_level - irx_df.loc[irx_prior[-91], "Close"])
        elif len(irx_prior) >= 1:
            irx_level = float(irx_df.loc[irx_prior[-1], "Close"])
            irx_chg_90d = 0.0
        else:
            irx_level, irx_chg_90d = 0.0, 0.0
        policy_regime = _assign_policy_regime(irx_chg_90d)

        vix_prior = vix_df.index[vix_df.index <= econ_dt]
        vix_level = float(vix_df.loc[vix_prior[-1], "Close"]) if len(vix_prior) else 20.0

        econ_spy_prior = trading_dates[trading_dates <= econ_dt]
        if len(econ_spy_prior) >= 21:
            prior_20d_vol = float(spy_daily_ret.loc[econ_spy_prior[-20:]].std(ddof=1) * np.sqrt(252))
            prior_20d_ret = float((spy_df.loc[econ_spy_prior[-1], "Close"] / spy_df.loc[econ_spy_prior[-21], "Close"]) - 1.0)
        else:
            prior_20d_vol, prior_20d_ret = 0.15, 0.0

        # 5. Event-study observables on Beige Book release day T (and T-1 -> T -> T+1)
        rel_day_ret_oc = 0.0
        rel_day_ret_cc = 0.0
        overnight_gap = 0.0
        abn_volume = 1.0
        abn_intraday_vol = 1.0
        if len(prior_dates) >= 22:
            t0 = prior_dates[-1]
            tm1 = prior_dates[-2]
            rel_day_ret_oc = float((spy_df.loc[t0, "Close"] / spy_df.loc[t0, "Open"]) - 1.0)
            rel_day_ret_cc = float((spy_df.loc[t0, "Close"] / spy_df.loc[tm1, "Close"]) - 1.0)
            base_vol = float(spy_df.loc[prior_dates[-21:-1], "Volume"].mean())
            abn_volume = float(spy_df.loc[t0, "Volume"] / base_vol) if base_vol > 0 else 1.0
            base_rng = float(spy_intraday_range.loc[prior_dates[-21:-1]].mean())
            abn_intraday_vol = float(spy_intraday_range.loc[t0] / base_rng) if base_rng > 0 else 1.0
            fut_dates = trading_dates[trading_dates > pub_dt]
            if len(fut_dates) >= 1:
                overnight_gap = float((spy_df.loc[fut_dates[0], "Open"] / spy_df.loc[t0, "Close"]) - 1.0)

        rows_extra.append(
            {
                "outcome_end_date": out_end_str,
                "target_label": target_lbl,
                "hist_return": round(hist_c2c, 6),
                "forward_5d_return": round(fwd_ret, 6),
                "hist_return_open_to_open": round(hist_o2o, 6),
                "contemp_outcome_end_date": c_end_str,
                "contemp_5d_return": round(c_ret, 6),
                "contemp_label": c_lbl,
                "irx_level": round(irx_level, 4),
                "irx_chg_90d": round(irx_chg_90d, 4),
                "policy_regime": policy_regime,
                "vix_level": round(vix_level, 3),
                "prior_20d_vol": round(prior_20d_vol, 5),
                "prior_20d_ret": round(prior_20d_ret, 6),
                "release_day_ret_oc": round(rel_day_ret_oc, 6),
                "release_day_ret_cc": round(rel_day_ret_cc, 6),
                "overnight_gap_ret": round(overnight_gap, 6),
                "abnormal_volume_T": round(abn_volume, 4),
                "abnormal_intraday_vol_T": round(abn_intraday_vol, 4),
            }
        )

    aligned_df = pd.concat([docs_df.reset_index(drop=True), pd.DataFrame(rows_extra)], axis=1)
    aligned_df = pair_contemporaneous_fomc_cycles(aligned_df)

    ordered_cols = [
        "doc_id",
        "text",
        "meeting_date",
        "public_release_date",
        "outcome_end_date",
        "source",
        "target_label",
        "hist_return",
        "forward_5d_return",
        "hist_return_open_to_open",
        "contemp_outcome_end_date",
        "contemp_5d_return",
        "contemp_label",
        "paired_doc_id",
        "doc_series",
        "irx_level",
        "irx_chg_90d",
        "policy_regime",
        "vix_level",
        "prior_20d_vol",
        "prior_20d_ret",
        "release_day_ret_oc",
        "release_day_ret_cc",
        "overnight_gap_ret",
        "abnormal_volume_T",
        "abnormal_intraday_vol_T",
        "source_url",
    ]
    return aligned_df[ordered_cols]


def build_event_study_panel(bb_df: pd.DataFrame, spy_df: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs a daily event-study panel (tau = -5 .. +5 trading days around each Beige Book
    release date T) with abnormal returns, cumulative abnormal returns (CAR), abnormal volume,
    and abnormal intraday volatility (baseline window: tau in [-25, -6]).
    """
    td = spy_df.index
    daily_ret = spy_df["Close"].pct_change()
    intraday_rng = (spy_df["High"] - spy_df["Low"]) / spy_df["Open"]
    panel_rows: List[Dict[str, Any]] = []

    for _, row in bb_df.iterrows():
        pub_dt = pd.to_datetime(row["public_release_date"])
        pos_arr = np.where(td <= pub_dt)[0]
        if len(pos_arr) == 0:
            continue
        t_idx = int(pos_arr[-1])
        if t_idx < 26 or t_idx + 6 >= len(td):
            continue

        est_slice = slice(t_idx - 25, t_idx - 5)
        mean_ret = float(daily_ret.iloc[est_slice].mean())
        mean_vol = float(spy_df["Volume"].iloc[est_slice].mean())
        mean_rng = float(intraday_rng.iloc[est_slice].mean())

        car = 0.0
        for tau in range(-5, 6):
            i = t_idx + tau
            r_tau = float(daily_ret.iloc[i])
            ar_tau = r_tau - mean_ret
            car += ar_tau
            panel_rows.append(
                {
                    "doc_id": row["doc_id"],
                    "public_release_date": row["public_release_date"],
                    "tau": tau,
                    "trade_date": td[i].strftime("%Y-%m-%d"),
                    "ret": round(r_tau, 6),
                    "abnormal_ret": round(ar_tau, 6),
                    "car": round(car, 6),
                    "abn_volume": round(float(spy_df["Volume"].iloc[i] / mean_vol), 4) if mean_vol > 0 else 1.0,
                    "abn_intraday_vol": round(float(intraday_rng.iloc[i] / mean_rng), 4) if mean_rng > 0 else 1.0,
                }
            )
    return pd.DataFrame(panel_rows)


def validate_processed_dataset(df: pd.DataFrame) -> None:
    """Strict Data Integrity Gate: zero NaNs, zero short/CID texts, exact 5-year lag, strict windows."""
    if df.empty:
        raise ValueError("Processed dataset is empty!")
    required_no_na = [
        "doc_id", "text", "meeting_date", "public_release_date",
        "outcome_end_date", "source", "target_label", "forward_5d_return",
    ]
    if df[required_no_na].isna().any().any():
        raise ValueError(f"NaN values detected in required columns:\n{df[required_no_na].isna().sum()}")

    char_lengths = df["text"].astype(str).str.strip().str.len()
    if (char_lengths < MIN_VALID_TEXT_CHARS).any():
        bad_ids = df.loc[char_lengths < MIN_VALID_TEXT_CHARS, "doc_id"].tolist()
        raise ValueError(f"Zero/short text detected in documents: {bad_ids}")

    bad_encoding = df["text"].astype(str).apply(lambda s: not is_clean_extracted_text(s))
    if bad_encoding.any():
        bad_ids = df.loc[bad_encoding, "doc_id"].tolist()
        raise ValueError(f"Corrupted PDF font encoding or boilerplate detected in: {bad_ids}")

    gb = df[df["source"] == "Greenbook"]
    expected_pub = pd.to_datetime(gb["meeting_date"]) + pd.DateOffset(years=5)
    actual_pub = pd.to_datetime(gb["public_release_date"])
    if not (expected_pub == actual_pub).all():
        raise ValueError("TA Rule 1 violation: Greenbook public_release_date != meeting_date + 5 years!")

    if not (pd.to_datetime(df["outcome_end_date"]) > pd.to_datetime(df["public_release_date"])).all():
        raise ValueError("TA Rule 2 violation: outcome_end_date must be strictly after public_release_date!")


def print_data_quality_summary(df: pd.DataFrame) -> None:
    gb_df = df[df["source"] == "Greenbook"]
    bb_df = df[df["source"] == "BeigeBook"]
    paired_bb = int((bb_df["paired_doc_id"].astype(str).str.len() > 0).sum())
    print("-" * 92)
    print("[20-YEAR DATA QUALITY & INTEGRITY AUDIT — ZERO EMPTY / CORRUPTED DOCUMENTS]")
    print(
        f"  Greenbooks / Tealbook A : {len(gb_df):3d} docs | "
        f"chars [{gb_df['text'].str.len().min()}, {gb_df['text'].str.len().max()}] | "
        f"meetings {gb_df['meeting_date'].min()} -> {gb_df['meeting_date'].max()} | "
        f"public {gb_df['public_release_date'].min()} -> {gb_df['public_release_date'].max()}"
    )
    print(
        f"  Beige Books (Queries)   : {len(bb_df):3d} docs | "
        f"chars [{bb_df['text'].str.len().min()}, {bb_df['text'].str.len().max()}] | "
        f"releases {bb_df['public_release_date'].min()} -> {bb_df['public_release_date'].max()} | "
        f"paired FOMC cycles: {paired_bb}"
    )
    print(
        f"  Beige Book 5d Labels    : {bb_df['target_label'].value_counts().to_dict()} | "
        f"Policy regimes: {bb_df['policy_regime'].value_counts().to_dict()}"
    )
    print("-" * 92)


def run_ingestion(
    try_live_scrape: bool = True,
    allow_offline_fallback: bool = False,
) -> pd.DataFrame:
    os.makedirs(DATA_DIR, exist_ok=True)
    print("[1/5] Downloading & parsing 2000-2020 Greenbook/Tealbook A PDFs & 2006-2025 Beige Books...")
    docs_df = generate_fed_documents(try_live_scrape=try_live_scrape, allow_offline_fallback=allow_offline_fallback)

    print("[2/5] Downloading SPY OHLCV, ^IRX, and ^VIX daily series via yfinance...")
    spy_df, irx_df, vix_df = download_market_data()

    print("[3/5] Aligning public_release_date, dual outcome clocks, macro regimes, and FOMC pairings...")
    processed_df = align_market_data_and_labels(docs_df, spy_df, irx_df, vix_df)

    print("[4/5] Running strict data integrity & zero-empty-value validation...")
    validate_processed_dataset(processed_df)
    print_data_quality_summary(processed_df)
    processed_df.to_csv(OUTPUT_CSV_PATH, index=False)

    print("[5/5] Building daily event-study panel (tau = -5 .. +5 around every Beige Book)...")
    bb_df = processed_df[processed_df["source"] == "BeigeBook"].reset_index(drop=True)
    panel_df = build_event_study_panel(bb_df, spy_df)
    panel_df.to_csv(EVENT_STUDY_CSV_PATH, index=False)
    print(f"[SUCCESS] Saved {len(processed_df)} docs -> {OUTPUT_CSV_PATH} and {len(panel_df)} event-study rows -> {EVENT_STUDY_CSV_PATH}")
    return processed_df


if __name__ == "__main__":
    run_ingestion(try_live_scrape=True)
