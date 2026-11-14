"""
src/data_ingestion.py
Data Ingestion, Integrity Audit & Market Alignment Pipeline for GreenBook-FinRAG.

Enforces TA Rules:
1. Greenbook public_release_date = meeting_date + 5 calendar years.
2. Market alignment enters at next-day Open (first trading day strictly after public_release_date).
3. 5-day forward SPY return determines target_label: Up (> +1%), Down (< -1%), else Flat.
4. Tracks exact outcome_end_date (when the 5-day return window closes) to prevent look-ahead bias.
5. Strictly validates zero empty/corrupted texts, zero NaNs, and clean alphanumeric content across all records.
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

UP_THRESHOLD = 0.01     # +1.0%
DOWN_THRESHOLD = -0.01  # -1.0%
FORWARD_HORIZON_DAYS = 5
MIN_VALID_TEXT_CHARS = 180

FED_BASE_URL = "https://www.federalreserve.gov"


class LiveDataUnavailableError(RuntimeError):
    """Raised when the live Federal Reserve scrape or SPY download cannot be completed.

    The 12-document offline corpus and the synthetic SPY calendar are not substitutes
    for the experiment. They are available only when the caller passes
    allow_offline_fallback=True. A dropped VPN connection must not print SUCCESS
    over a toy dataset.
    """


_USED_OFFLINE_FALLBACK = False


def _mark_offline_fallback() -> None:
    global _USED_OFFLINE_FALLBACK
    _USED_OFFLINE_FALLBACK = True
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Academic-NLP-Research-GreenBook-FinRAG)"}


# Deterministic offline fallback corpus (used ONLY if federalreserve.gov is unreachable)
FALLBACK_GREENBOOKS: List[Dict[str, str]] = [
    {
        "doc_id": "GB_2015_03_18",
        "meeting_date": "2015-03-18",
        "pdf_url": f"{FED_BASE_URL}/monetarypolicy/files/FOMC20150318tealbooka20150311.pdf",
        "fallback_text": (
            "Domestic Economic Developments and Outlook: Staff projection notes moderate real GDP expansion "
            "slowed by winter weather and West Coast port disruptions. Labor market slack continues to diminish "
            "with payroll gains outpacing expectations and unemployment trending toward 5.3 percent. Core PCE "
            "inflation remains subdued near 1.3 percent due to lower energy pass-through and dollar appreciation."
        ),
    },
    {
        "doc_id": "GB_2016_06_15",
        "meeting_date": "2016-06-15",
        "pdf_url": f"{FED_BASE_URL}/monetarypolicy/files/FOMC20160615tealbooka20160608.pdf",
        "fallback_text": (
            "Domestic Economic Developments and Outlook: Staff assessment highlights a step-down in payroll gains "
            "alongside tightening manufacturing margins. Business fixed investment remains soft in the energy "
            "sector, while household consumption grows solidly on rising real disposable income and supportive "
            "financial conditions."
        ),
    },
    {
        "doc_id": "GB_2017_09_20",
        "meeting_date": "2017-09-20",
        "pdf_url": f"{FED_BASE_URL}/monetarypolicy/files/FOMC20170920tealbooka20170908.pdf",
        "fallback_text": (
            "Domestic Economic Developments and Outlook: Notwithstanding hurricane disruptions, real GDP growth "
            "stepped up to an annualized 3.0 percent pace. Tight labor markets across districts are generating "
            "localized wage pressures in skilled trades. Staff projects gradual balance sheet normalization and "
            "firmer core inflation over the medium term."
        ),
    },
    {
        "doc_id": "GB_2018_03_21",
        "meeting_date": "2018-03-21",
        "pdf_url": f"{FED_BASE_URL}/monetarypolicy/files/FOMC20180321tealbooka20180309.pdf",
        "fallback_text": (
            "Domestic Economic Developments and Outlook: Fiscal stimulus from tax legislation and the Bipartisan "
            "Budget Act boosts near-term aggregate demand above potential output. Resource utilization continues "
            "to tighten with payroll gains running well above trend, while input costs rise amid newly announced "
            "tariff measures."
        ),
    },
    {
        "doc_id": "GB_2018_06_13",
        "meeting_date": "2018-06-13",
        "pdf_url": f"{FED_BASE_URL}/monetarypolicy/files/FOMC20180613tealbooka20180601.pdf",
        "fallback_text": (
            "Domestic Economic Developments and Outlook: Consumer spending and business equipment outlays are "
            "expanding briskly. Core PCE inflation has reached the 2.0 percent objective. Staff sees upward "
            "pressure on the federal funds rate path as labor shortages intensify across service and freight sectors."
        ),
    },
    {
        "doc_id": "GB_2018_12_19",
        "meeting_date": "2018-12-19",
        "pdf_url": f"{FED_BASE_URL}/monetarypolicy/files/FOMC20181219tealbooka20181207.pdf",
        "fallback_text": (
            "Domestic Economic Developments and Outlook: Equity market volatility has increased and corporate "
            "credit spreads have widened noticeably. Global growth momentum has moderated and trade policy "
            "uncertainty weighs on capital expenditure plans, though domestic payrolls remain solid."
        ),
    },
    {
        "doc_id": "GB_2019_05_01",
        "meeting_date": "2019-05-01",
        "pdf_url": f"{FED_BASE_URL}/monetarypolicy/files/FOMC20190501tealbooka20190419.pdf",
        "fallback_text": (
            "Domestic Economic Developments and Outlook: First-quarter real GDP growth exceeded expectations on "
            "inventory accumulation and net exports, while underlying private domestic final purchases moderated. "
            "Core inflation dipped on transitory apparel and portfolio management components."
        ),
    },
    {
        "doc_id": "GB_2020_03_15",
        "meeting_date": "2020-03-15",
        "pdf_url": f"{FED_BASE_URL}/monetarypolicy/files/FOMC20200315tealbooka20200306.pdf",
        "fallback_text": (
            "Domestic Economic Developments and Outlook: The COVID-19 outbreak and financial market reactions "
            "trigger a sharp near-term forecast downgrade, with abrupt contractions in travel and service "
            "consumption, severe financial market illiquidity, and surging jobless claims."
        ),
    },
]

FALLBACK_BEIGE_BOOKS: List[Dict[str, str]] = [
    {
        "doc_id": "BB_2023_10_18",
        "meeting_date": "2023-10-18",
        "html_url": f"{FED_BASE_URL}/monetarypolicy/beigebook202310.htm",
        "pdf_url": f"{FED_BASE_URL}/monetarypolicy/files/BeigeBook_20231018.pdf",
        "fallback_text": (
            "Overall Economic Activity: Most Districts indicated little to no change in overall economic activity "
            "since the September report. Consumer spending was mixed as credit balances rose and households became "
            "more price sensitive. Labor market tightness continued to ease gradually with moderated wage growth."
        ),
    },
    {
        "doc_id": "BB_2023_11_29",
        "meeting_date": "2023-11-29",
        "html_url": f"{FED_BASE_URL}/monetarypolicy/beigebook202311.htm",
        "pdf_url": f"{FED_BASE_URL}/monetarypolicy/files/BeigeBook_20231129.pdf",
        "fallback_text": (
            "Overall Economic Activity: Economic activity slowed slightly on balance across Federal Reserve "
            "Districts. Retailers reported cautious discretionary spending ahead of the holiday season, while "
            "elevated interest rates constrained commercial real estate lending and residential construction."
        ),
    },
    {
        "doc_id": "BB_2024_01_17",
        "meeting_date": "2024-01-17",
        "html_url": f"{FED_BASE_URL}/monetarypolicy/beigebook202401-summary.htm",
        "pdf_url": f"{FED_BASE_URL}/publications/files/BeigeBook_20240117.pdf",
        "fallback_text": (
            "Overall Economic Activity: A majority of the twelve Federal Reserve Districts reported little or no "
            "change in economic activity. Consumers delivered seasonal holiday spending via stronger discount "
            "seeking, while manufacturing activity decreased in nearly all Districts. Expectations of easing "
            "interest rates supported optimism for late 2024."
        ),
    },
    {
        "doc_id": "BB_2024_03_06",
        "meeting_date": "2024-03-06",
        "html_url": f"{FED_BASE_URL}/monetarypolicy/beigebook202402-summary.htm",
        "pdf_url": f"{FED_BASE_URL}/monetarypolicy/files/BeigeBook_20240306.pdf",
        "fallback_text": (
            "Overall Economic Activity: Economic activity increased slightly on balance across the Districts. "
            "Employment rose at a slight to modest pace as labor availability improved, while price pressures "
            "persisted in freight shipping and insurance categories."
        ),
    },
]


def normalize_fed_text(raw_text: str) -> str:
    """
    Normalizes PDF/HTML typography for clean NLP tokenization, RAG embedding,
    and downstream dictionary/glossary analysis:
    - Rejoins PDF line-wrap syllable hyphenations (e.g., `manufac-\\nturing` -> `manufacturing`)
      while preserving true hyphenated macroeconomic compounds (`near-term`, `supply-chain`).
    - Normalizes smart quotes, dashes, and PDF Wingdings bullets (`\\uf0b7`, `■`).
    """
    text = raw_text
    # Rejoin line-broken words at newline boundaries only
    text = re.sub(r"([a-z])-\s*\n\s*([a-z])", r"\1\2", text)
    # Normalize unicode bullets, quotes, and dashes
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
    """
    Truncates text up to `max_chars` strictly on a complete sentence (or word) boundary
    so zero half-cut words pollute dictionary/glossary tokenization.
    """
    if len(text) <= max_chars:
        return text
    window = text[:max_chars]
    last_period = window.rfind(". ")
    if last_period >= int(max_chars * 0.75):
        return window[: last_period + 1].strip()
    last_space = window.rfind(" ")
    return window[:last_space].strip() if last_space > 0 else window.strip()


def is_clean_extracted_text(text: Optional[str], min_chars: int = MIN_VALID_TEXT_CHARS) -> bool:
    """
    Verifies that extracted PDF/HTML text is non-empty, free of unmapped PDF font CIDs
    like `(cid:131)`, free of UTF-8 mojibake (`â€`), free of `.gov` banner boilerplate,
    and predominantly readable text.
    """
    if not text or len(text.strip()) < min_chars:
        return False
    if "(cid:" in text or "â\x80" in text:
        return False
    if "Official websites use .gov" in text:
        return False
    alpha_ratio = sum(ch.isalpha() for ch in text) / max(len(text), 1)
    return alpha_ratio >= 0.55


def scrape_greenbook_pdf_sample(pdf_url: str, timeout: int = 35) -> Optional[str]:
    """
    Downloads an official Federal Reserve Tealbook A (Greenbook) PDF and extracts the
    'Domestic Economic Developments and Outlook' narrative using pdfplumber, cropping out
    vertical margin tab watermarks and classification headers/footers.
    """
    try:
        response = requests.get(pdf_url, headers=HTTP_HEADERS, timeout=timeout)
        response.raise_for_status()
        if len(response.content) < 10_000:
            return None

        extracted_chunks: List[str] = []
        with pdfplumber.open(io.BytesIO(response.content)) as pdf:
            # Pages 4-14 (0-indexed 3..13) hold Domestic Economic Developments & Outlook
            start_idx = 3 if len(pdf.pages) > 3 else 0
            end_idx = min(14, len(pdf.pages))
            for page in pdf.pages[start_idx:end_idx]:
                # Crop left/right margins (60pt) and top/bottom headers (70pt/55pt)
                cropped = page.crop((60, 70, max(page.width - 60, 100), max(page.height - 55, 100)))
                raw_text = cropped.extract_text() or ""
                if "intentionally blank" in raw_text.lower():
                    continue
                if "Domestic Economic Developments" in raw_text or len(extracted_chunks) > 0:
                    cleaned = normalize_fed_text(raw_text)
                    if len(cleaned) > 120:
                        extracted_chunks.append(cleaned)
                if sum(len(c) for c in extracted_chunks) >= 4400:
                    break

        full_text = truncate_clean_boundary(" ".join(extracted_chunks), max_chars=4000)
        return full_text if is_clean_extracted_text(full_text) else None
    except Exception as exc:
        print(f"[INFO] Live Greenbook PDF scrape skipped/blocked for {pdf_url}: {exc}")
        return None


def scrape_beige_book_sample(
    html_url: str, pdf_url: Optional[str] = None, timeout: int = 25
) -> Optional[str]:
    """
    Extracts the National Summary narrative from a Federal Reserve Beige Book release.
    1. First attempts clean UTF-8 HTML extraction scoped strictly to `<div id="article">`
       (avoiding `.gov` header banners and Latin-1 mojibake).
    2. If HTML is unavailable or short, falls back to parsing the official Beige Book PDF
       via `pdfplumber` and verifying zero `(cid:...)` font-encoding artifacts.
    """
    # 1. Scoped UTF-8 HTML National Summary extraction
    if html_url:
        try:
            response = requests.get(html_url, headers=HTTP_HEADERS, timeout=timeout)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, "html.parser", from_encoding="utf-8")
            article = soup.find("div", id="article") or soup.find("main")
            if article is not None:
                paragraphs = [
                    p.get_text(" ", strip=True)
                    for p in article.find_all("p")
                    if len(p.get_text(strip=True)) > 80
                ]
                html_text = truncate_clean_boundary(
                    normalize_fed_text(" ".join(paragraphs)), max_chars=4000
                )
                if is_clean_extracted_text(html_text):
                    return html_text
        except Exception as exc:
            print(f"[INFO] Beige Book HTML fetch fallback to PDF for {html_url}: {exc}")

    # 2. Official Beige Book PDF extraction via pdfplumber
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
                    if "Overall Economic Activity" in raw_text:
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
            print(f"[INFO] Live Beige Book PDF scrape skipped/blocked for {pdf_url}: {exc}")

    return None


def discover_live_fed_catalog(
    gb_years: range = range(2012, 2021),
    bb_years: range = range(2022, 2026),
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Crawls official Federal Reserve historical FOMC pages (2012-2020 Tealbook A PDFs ->
    public_release_date 2017-2025) and Beige Book archive pages (2022-2025) to discover
    authentic document URLs and meeting/release dates.
    """
    gb_catalog: List[Dict[str, str]] = []
    seen_gb_ids = set()

    for yr in gb_years:
        index_url = f"{FED_BASE_URL}/monetarypolicy/fomchistorical{yr}.htm"
        resp = requests.get(index_url, headers=HTTP_HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for anchor in soup.find_all("a", href=True):
            href = anchor["href"]
            if "tealbooka" in href.lower():
                match = re.search(r"FOMC(\d{8})tealbooka", href, re.IGNORECASE)
                if match:
                    ds = match.group(1)
                    doc_id = f"GB_{ds[:4]}_{ds[4:6]}_{ds[6:8]}"
                    if doc_id not in seen_gb_ids:
                        seen_gb_ids.add(doc_id)
                        full_pdf_url = href if href.startswith("http") else f"{FED_BASE_URL}{href}"
                        gb_catalog.append(
                            {
                                "doc_id": doc_id,
                                "meeting_date": f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}",
                                "pdf_url": full_pdf_url,
                            }
                        )

    bb_catalog: List[Dict[str, str]] = []
    seen_bb_ids = set()

    for yr in bb_years:
        index_url = f"{FED_BASE_URL}/monetarypolicy/beigebook{yr}.htm"
        resp = requests.get(index_url, headers=HTTP_HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for row in soup.find_all("tr"):
            links = [a["href"] for a in row.find_all("a", href=True)]
            html_links = [l for l in links if l.lower().endswith(".htm")]
            pdf_links = [l for l in links if l.lower().endswith(".pdf")]
            if html_links and pdf_links:
                match = re.search(r"BeigeBook_(\d{8})\.pdf", pdf_links[0], re.IGNORECASE)
                if match:
                    ds = match.group(1)
                    doc_id = f"BB_{ds[:4]}_{ds[4:6]}_{ds[6:8]}"
                    if doc_id not in seen_bb_ids:
                        seen_bb_ids.add(doc_id)
                        h_url = html_links[0] if html_links[0].startswith("http") else f"{FED_BASE_URL}{html_links[0]}"
                        p_url = pdf_links[0] if pdf_links[0].startswith("http") else f"{FED_BASE_URL}{pdf_links[0]}"
                        bb_catalog.append(
                            {
                                "doc_id": doc_id,
                                "meeting_date": f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}",
                                "html_url": h_url,
                                "pdf_url": p_url,
                            }
                        )

    return gb_catalog, bb_catalog


def _offline_fed_documents() -> pd.DataFrame:
    """Curated 12-document corpus. Not valid experiment data."""
    records: List[Dict[str, Any]] = []
    for item in FALLBACK_GREENBOOKS:
        m_date = pd.to_datetime(item["meeting_date"])
        pub_date = m_date + pd.DateOffset(years=5)
        records.append(
            {
                "doc_id": item["doc_id"],
                "text": item["fallback_text"],
                "meeting_date": m_date.strftime("%Y-%m-%d"),
                "public_release_date": pub_date.strftime("%Y-%m-%d"),
                "source": "Greenbook",
            }
        )

    for item in FALLBACK_BEIGE_BOOKS:
        m_date = pd.to_datetime(item["meeting_date"])
        records.append(
            {
                "doc_id": item["doc_id"],
                "text": item["fallback_text"],
                "meeting_date": m_date.strftime("%Y-%m-%d"),
                "public_release_date": m_date.strftime("%Y-%m-%d"),
                "source": "BeigeBook",
            }
        )

    print(
        "[OFFLINE FALLBACK] Using the 12-document curated corpus. "
        "These rows are not the live Federal Reserve scrape."
    )
    _mark_offline_fallback()
    return pd.DataFrame(records)


def generate_fed_documents(
    try_live_scrape: bool = True,
    max_workers: int = 6,
    allow_offline_fallback: bool = False,
) -> pd.DataFrame:
    """
    Builds the corpus of Federal Reserve Greenbooks/Tealbooks (2012-2020 meetings,
    giving public_release_date values spanning 2017-2025 under the 5-year lag rule)
    and Beige Books (2022-2025).

    Live mode requires every discovered PDF/HTML to extract. A partial scrape or a
    dropped connection raises LiveDataUnavailableError. The 12-document offline corpus
    is used only when try_live_scrape is False or allow_offline_fallback is True.
    """
    if not try_live_scrape:
        return _offline_fed_documents()

    try:
        gb_catalog, bb_catalog = discover_live_fed_catalog()
    except Exception as exc:
        if allow_offline_fallback:
            print(f"[WARN] Live Federal Reserve discovery failed ({exc}).")
            return _offline_fed_documents()
        raise LiveDataUnavailableError(
            f"Federal Reserve catalog request failed ({exc}). "
            "Refusing to substitute the 12-document offline corpus. "
            "Retry off VPN, or pass allow_offline_fallback=True if you explicitly want the toy corpus."
        ) from exc

    if not gb_catalog or not bb_catalog:
        message = (
            f"Federal Reserve catalog was empty (Greenbooks={len(gb_catalog)}, "
            f"Beige Books={len(bb_catalog)})."
        )
        if allow_offline_fallback:
            print(f"[WARN] {message}")
            return _offline_fed_documents()
        raise LiveDataUnavailableError(message)

    print(
        f"[LIVE SCRAPE] Discovered {len(gb_catalog)} official Tealbook A PDFs (2012-2020) "
        f"and {len(bb_catalog)} Beige Books (2022-2025) on federalreserve.gov."
    )

    def _fetch_gb_record(item: Dict[str, str]) -> Optional[Dict[str, Any]]:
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
        }

    def _fetch_bb_record(item: Dict[str, str]) -> Optional[Dict[str, Any]]:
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
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        gb_results = list(executor.map(_fetch_gb_record, gb_catalog))
        bb_results = list(executor.map(_fetch_bb_record, bb_catalog))

    missing_gb = [item["doc_id"] for item, row in zip(gb_catalog, gb_results) if row is None]
    missing_bb = [item["doc_id"] for item, row in zip(bb_catalog, bb_results) if row is None]
    gb_ok = [row for row in gb_results if row is not None]
    bb_ok = [row for row in bb_results if row is not None]

    if missing_gb or missing_bb:
        message = (
            f"Live scrape incomplete: {len(gb_ok)}/{len(gb_catalog)} Greenbooks and "
            f"{len(bb_ok)}/{len(bb_catalog)} Beige Books. "
            f"Missing Greenbooks: {missing_gb or 'none'}. Missing Beige Books: {missing_bb or 'none'}."
        )
        if allow_offline_fallback:
            print(f"[WARN] {message}")
            return _offline_fed_documents()
        raise LiveDataUnavailableError(
            message + " Refusing to write a partial or offline dataset."
        )

    records = sorted(gb_ok, key=lambda x: x["meeting_date"]) + sorted(
        bb_ok, key=lambda x: x["meeting_date"]
    )
    print(
        f"[LIVE SCRAPE] Verified non-empty extraction for {len(gb_ok)}/{len(gb_catalog)} "
        f"Greenbook PDFs and {len(bb_ok)}/{len(bb_catalog)} Beige Books."
    )
    return pd.DataFrame(records)


def _synthetic_spy(start_date: str, end_date: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed=42)
    b_days = pd.bdate_range(start=start_date, end=end_date)
    daily_rets = rng.normal(loc=0.0004, scale=0.009, size=len(b_days))
    close_prices = 200.0 * np.cumprod(1.0 + daily_rets)
    open_prices = close_prices * (1.0 + rng.normal(0.0, 0.002, size=len(b_days)))
    print("[OFFLINE FALLBACK] Using synthetic SPY prices. These returns are not market data.")
    _mark_offline_fallback()
    return pd.DataFrame({"Open": open_prices, "Close": close_prices}, index=b_days)


def download_spy_data(
    start_date: str = "2014-01-01",
    end_date: str = "2026-11-01",
    allow_synthetic: bool = False,
) -> pd.DataFrame:
    """
    Downloads daily SPY OHLCV data via yfinance.

    A failed download raises LiveDataUnavailableError unless allow_synthetic is True.
    Synthetic prices must never be saved under a SUCCESS banner.
    """
    try:
        df = yf.download("SPY", start=start_date, end=end_date, progress=False, auto_adjust=True)
        if df is not None and not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "Close"]].dropna()
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df.sort_index()
            if df.empty:
                raise LiveDataUnavailableError("yfinance returned no SPY Open/Close rows.")
            return df
        raise LiveDataUnavailableError("yfinance returned an empty SPY frame.")
    except LiveDataUnavailableError:
        if allow_synthetic:
            print("[WARN] yfinance returned no SPY rows.")
            return _synthetic_spy(start_date, end_date)
        raise
    except Exception as exc:
        if allow_synthetic:
            print(f"[WARN] yfinance live fetch failed ({exc}).")
            return _synthetic_spy(start_date, end_date)
        raise LiveDataUnavailableError(
            f"yfinance SPY download failed ({exc}). "
            "Refusing to label documents with synthetic prices. "
            "Retry the download, or pass allow_synthetic=True for a non-experiment run."
        ) from exc


def align_market_data_and_labels(docs_df: pd.DataFrame, spy_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aligns each document to SPY using public_release_date as the information timestamp.

    This is intentional, including for Greenbooks. meeting_date is when the staff wrote
    the document; public_release_date (meeting_date + 5 years) is when that text could
    have been known. The 5-day label is the SPY move once the text is public:

        entry = first trading day strictly after public_release_date (T+1 Open)
        exit  = five trading days later (T+6 Open)
        target_label / 5d_SPY_Outcome = that window

    It is not the return in the week of the FOMC meeting. Gating retrieval on
    meeting_date would leak a still-secret Greenbook. Measuring the return from
    meeting_date would also make outcome_end_date ~5 years before public release,
    so the second gate (outcome_end_date < query_date) would never bind. Both gates
    are required because a Greenbook can be public while its post-release 5-day
    window is still open.

    - hist_return: past 5-trading-day Close-to-Close return ending on or before public_release_date.
    - outcome_end_date: the trading date of Open_{T+6}.
    """
    trading_dates = spy_df.index

    outcome_end_dates: List[str] = []
    target_labels: List[str] = []
    hist_returns: List[float] = []
    forward_returns: List[float] = []

    for _, row in docs_df.iterrows():
        pub_dt = pd.to_datetime(row["public_release_date"])

        # 1. Past 5-day return strictly on or before public_release_date (zero look-ahead)
        prior_dates = trading_dates[trading_dates <= pub_dt]
        if len(prior_dates) >= (FORWARD_HORIZON_DAYS + 1):
            p_end = spy_df.loc[prior_dates[-1], "Close"]
            p_start = spy_df.loc[prior_dates[-(FORWARD_HORIZON_DAYS + 1)], "Close"]
            hist_ret = float((p_end / p_start) - 1.0)
        else:
            hist_ret = 0.0

        # 2. Next-day Open entry (strictly after public_release_date) + 5 trading days forward
        future_dates = trading_dates[trading_dates > pub_dt]
        if len(future_dates) > FORWARD_HORIZON_DAYS:
            entry_dt = future_dates[0]                      # T+1 Open
            exit_dt = future_dates[FORWARD_HORIZON_DAYS]    # T+6 Open (5 full trading days held)
            entry_open = float(spy_df.loc[entry_dt, "Open"])
            exit_open = float(spy_df.loc[exit_dt, "Open"])
            fwd_ret = (exit_open / entry_open) - 1.0
            out_end_str = exit_dt.strftime("%Y-%m-%d")
        else:
            out_end_dt = pub_dt + pd.Timedelta(days=7)
            out_end_str = out_end_dt.strftime("%Y-%m-%d")
            fwd_ret = 0.0

        # 3. Assign ternary target label (Up > +1%, Down < -1%, else Flat)
        if fwd_ret > UP_THRESHOLD:
            label = "Up"
        elif fwd_ret < DOWN_THRESHOLD:
            label = "Down"
        else:
            label = "Flat"

        outcome_end_dates.append(out_end_str)
        target_labels.append(label)
        hist_returns.append(round(hist_ret, 6))
        forward_returns.append(round(fwd_ret, 6))

    aligned_df = docs_df.copy()
    aligned_df["outcome_end_date"] = outcome_end_dates
    aligned_df["target_label"] = target_labels
    aligned_df["hist_return"] = hist_returns
    aligned_df["forward_5d_return"] = forward_returns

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
    ]
    return aligned_df[ordered_cols]


def validate_processed_dataset(df: pd.DataFrame) -> None:
    """
    Strict Data Integrity Gate: ensures zero empty/0-byte text extracts, zero NaNs,
    exact 5-year Greenbook lag compliance, and strictly positive outcome windows.
    """
    if df.empty:
        raise ValueError("Processed dataset is empty!")
    if df.isna().any().any():
        raise ValueError(f"NaN values detected in dataset:\n{df.isna().sum()}")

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
    """Prints a transparent audit of document counts, text lengths, and label distribution."""
    gb_df = df[df["source"] == "Greenbook"]
    bb_df = df[df["source"] == "BeigeBook"]
    label_counts = bb_df["target_label"].value_counts().to_dict()

    print("-" * 88)
    print("[DATA QUALITY & INTEGRITY AUDIT — ZERO EMPTY / CORRUPTED DOCUMENTS]")
    print(
        f"  Greenbooks (Tealbook A PDFs) : {len(gb_df):2d} docs | "
        f"char len min={gb_df['text'].str.len().min()}, max={gb_df['text'].str.len().max()} | "
        f"release span: {gb_df['public_release_date'].min()} -> {gb_df['public_release_date'].max()}"
    )
    print(
        f"  Beige Books (Query Corpus)   : {len(bb_df):2d} docs | "
        f"char len min={bb_df['text'].str.len().min()}, max={bb_df['text'].str.len().max()} | "
        f"query span  : {bb_df['public_release_date'].min()} -> {bb_df['public_release_date'].max()}"
    )
    print(
        f"  Null / Empty / CID Errors    : 0 across all {len(df)} records | "
        f"Beige Book SPY 5d Labels: {label_counts}"
    )
    print("-" * 88)


def run_ingestion(
    try_live_scrape: bool = True,
    allow_offline_fallback: bool = False,
) -> pd.DataFrame:
    """
    Executes the full data ingestion pipeline and saves data/processed_dataset.csv.

    Default mode fails with LiveDataUnavailableError if federalreserve.gov or yfinance
    cannot supply the full live corpus. Pass allow_offline_fallback=True only for a
    deliberate offline dry run; that path is labeled OFFLINE and is not experiment data.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    global _USED_OFFLINE_FALLBACK
    _USED_OFFLINE_FALLBACK = False
    print("[1/4] Downloading & parsing Federal Reserve Greenbook PDFs & Beige Book releases...")
    docs_df = generate_fed_documents(
        try_live_scrape=try_live_scrape,
        allow_offline_fallback=allow_offline_fallback,
    )

    print("[2/4] Downloading SPY daily OHLCV market data via yfinance...")
    spy_df = download_spy_data(allow_synthetic=allow_offline_fallback or not try_live_scrape)

    print("[3/4] Aligning public_release_date, computing 5-day next-open returns & outcome_end_date...")
    processed_df = align_market_data_and_labels(docs_df, spy_df)

    print("[4/4] Running strict data integrity & zero-empty-value validation...")
    validate_processed_dataset(processed_df)
    print_data_quality_summary(processed_df)

    processed_df.to_csv(OUTPUT_CSV_PATH, index=False)
    if _USED_OFFLINE_FALLBACK:
        print(f"[OFFLINE] Saved {len(processed_df)} records to {OUTPUT_CSV_PATH}")
        print("[OFFLINE] This file is not the live 104-document experiment corpus.")
    else:
        print(f"[SUCCESS] Saved {len(processed_df)} live records to {OUTPUT_CSV_PATH}")
    return processed_df


if __name__ == "__main__":
    run_ingestion(try_live_scrape=True)
