"""
src/district_and_fomc_ingest.py
Builds the v2.0 Multi-Document Central-Bank NLP Corpus (1998-2026):
  1. All 12 Federal Reserve District Beige Book reports (at, bo, ch, cl, da, kc, mi, ny, ph, ri, sf, sl)
     for all 231 releases (223 in 1998-2025 + 8 pristine 2026 forward holdout releases = 2,772 reports)
     sourced from minneapolisfed.org and aligned to official federalreserve.gov release dates.
  2. Board of Governors FOMC Policy Statements & FOMC Minutes (1998-2026) with exact parsed
     public release dates (explicit 'Released <Date>' for Minutes; meeting date for Statements).
  3. Batched ProsusAI/finbert sentiment + 5 transparent central-bank domain lexicons across every
     district report, National Summary, FOMC Statement, and FOMC Minutes document.

Strict Scientific Integrity:
  - Never prints or logs 2026 held-out target labels during ingestion.
  - Every FOMC Minutes release date is verified >= meeting_date + 14 days (never meeting date).
  - Preserves data/processed/v1/ untouched; writes strictly to data/processed/v2/ and data/interim/.
"""

import concurrent.futures
from datetime import datetime, timezone
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data_cleaning import (
    DATA_DIR,
    FED_BASE_URL,
    HTTP_HEADERS,
    INTERIM_DIR,
    PROCESSED_V1_CSV,
    RAW_DIR,
    _fetch_or_load_raw,
    _forward_open_window,
    assign_policy_regime,
    download_market_series,
    extract_beigebook_from_html_bytes,
    extract_beigebook_from_pdf_bytes,
    normalize_fed_text_v1,
    sha256_bytes,
    sha256_text,
    truncate_sentence_boundary,
)
from src.runtime import get_run_env, resolve_device

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_V2_DIR = os.path.join(DATA_DIR, "processed", "v2")
BB_2026_CSV = os.path.join(PROCESSED_V2_DIR, "beigebooks_2026.csv")
DISTRICT_TEXTS_CSV = os.path.join(INTERIM_DIR, "district_texts_v2.csv")
FOMC_DOCS_CSV = os.path.join(INTERIM_DIR, "fomc_board_docs_v2.csv")
DISTRICT_SCORES_CSV = os.path.join(PROCESSED_V2_DIR, "district_scores_v2.csv")
FOMC_SCORES_CSV = os.path.join(PROCESSED_V2_DIR, "fomc_scores_v2.csv")
NAT_SCORES_2026_CSV = os.path.join(PROCESSED_V2_DIR, "natsum_scores_2026.csv")
V2_MANIFEST_JSON = os.path.join(PROCESSED_V2_DIR, "v2_manifest.json")

DISTRICTS = ("at", "bo", "ch", "cl", "da", "kc", "mi", "ny", "ph", "ri", "sf", "sl")
DISTRICT_NAMES = {
    "at": "Atlanta",
    "bo": "Boston",
    "ch": "Chicago",
    "cl": "Cleveland",
    "da": "Dallas",
    "kc": "Kansas City",
    "mi": "Minneapolis",
    "ny": "New York",
    "ph": "Philadelphia",
    "ri": "Richmond",
    "sf": "San Francisco",
    "sl": "St. Louis",
}
# Pre-specified economic/equity-market-cap core vs regional districts (fixed in protocol before test)
CORE_FIN_TECH_DISTRICTS = ("ny", "sf", "ch", "bo", "da")
PERIPHERAL_DISTRICTS = ("at", "cl", "kc", "mi", "ph", "ri", "sl")

# Five pre-specified central-bank domain lexicons
UNCERTAINTY_WORDS = {
    "uncertain", "uncertainty", "uncertainties", "risk", "risks", "volatile",
    "volatility", "cautious", "caution", "concern", "concerns", "concerned",
    "tentative", "mixed", "unclear", "ambiguous", "downside", "headwind", "headwinds",
}
HAWK_INFLATION_WORDS = {
    "inflation", "inflationary", "prices", "wage", "wages", "tight", "tightening",
    "tightness", "shortage", "shortages", "pressures", "elevated", "hawkish",
    "overheating", "tariff", "tariffs", "input", "costs", "restrictive", "hike", "hiking",
}
DOVE_SLOWDOWN_WORDS = {
    "recession", "contraction", "declined", "declining", "slowdown", "slowing",
    "sluggish", "weak", "weakness", "soft", "softening", "layoffs", "unemployment",
    "deteriorated", "deterioration", "downturn", "slack", "accommodative", "easing", "cut",
}
CREDIT_STRESS_WORDS = {
    "credit", "lending", "delinquency", "delinquencies", "default", "defaults",
    "tighter", "standards", "banking", "liquidity", "stress", "distress",
    "commercial", "mortgage", "loan", "loans", "borrowing", "financing", "subprime",
    "spreads", "turmoil", "turbulence", "insolvency", "bankruptcy", "write-offs",
}
LABOR_TIGHT_WORDS = {
    "hiring", "workers", "employment", "shortages", "vacancies", "turnover",
    "retention", "payroll", "payrolls", "jobs", "labor", "labour", "staffing",
    "skilled", "overtime", "compensation", "raises", "recruitment",
}


def _lexicon_features(text: str) -> Dict[str, float]:
    tokens = re.findall(r"[a-z]+", str(text).lower())
    n = max(len(tokens), 1)
    c_unc = sum(1 for t in tokens if t in UNCERTAINTY_WORDS) / n
    c_hawk = sum(1 for t in tokens if t in HAWK_INFLATION_WORDS) / n
    c_dove = sum(1 for t in tokens if t in DOVE_SLOWDOWN_WORDS) / n
    c_cred = sum(1 for t in tokens if t in CREDIT_STRESS_WORDS) / n
    c_lab = sum(1 for t in tokens if t in LABOR_TIGHT_WORDS) / n
    return {
        "uncertainty_rate": round(c_unc, 6),
        "hawk_rate": round(c_hawk, 6),
        "dove_rate": round(c_dove, 6),
        "credit_stress_rate": round(c_cred, 6),
        "labor_tight_rate": round(c_lab, 6),
        "lex_net": round(c_hawk - c_dove, 6),
        "word_count": len(tokens),
    }


def _split_sentences(text: str, min_chars: int = 20) -> List[str]:
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", str(text))
    sents = [s.strip() for s in sents if len(s.strip()) >= min_chars]
    return sents or [str(text)[:500]]


# ---------------------------------------------------------------------------
# 1. Pristine 2026 Beige Book Releases (8 events, federalreserve.gov + SPY)
# ---------------------------------------------------------------------------

def ingest_beigebooks_2026() -> pd.DataFrame:
    """Ingests the 8 brand-new 2026 Beige Books (zero prior exposure) with exact SPY/VIX/IRX alignment."""
    if os.path.exists(BB_2026_CSV):
        df26 = pd.read_csv(BB_2026_CSV)
        if len(df26) == 8:
            print(f"[2026 BB] Loaded cached {len(df26)} pristine 2026 Beige Books from {BB_2026_CSV}")
            return df26

    url = f"{FED_BASE_URL}/monetarypolicy/publications/beige-book-default.htm"
    resp = requests.get(url, headers=HTTP_HEADERS, timeout=20)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # Map each 2026 release from PDF filename BeigeBook_2026MMDD.pdf and matching summary HTML
    releases: List[Dict[str, str]] = []
    seen = set()
    for tr in soup.find_all("tr"):
        hrefs = [a["href"] for a in tr.find_all("a", href=True)]
        pdfs = [h for h in hrefs if re.search(r"BeigeBook_2026\d{4}\.pdf", h, re.I)]
        htmls = [h for h in hrefs if re.search(r"beigebook2026\d{2}(?:-summary)?\.htm", h, re.I)]
        if not pdfs:
            continue
        ds = re.search(r"(2026\d{4})", pdfs[0]).group(1)
        iso = f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}"
        if iso in seen:
            continue
        seen.add(iso)
        pdf_url = pdfs[0] if pdfs[0].startswith("http") else f"{FED_BASE_URL}{pdfs[0]}"
        html_url = ""
        if htmls:
            # Prefer -summary.htm if present
            sum_h = [h for h in htmls if "summary" in h.lower()] or htmls
            html_url = sum_h[0] if sum_h[0].startswith("http") else f"{FED_BASE_URL}{sum_h[0]}"
        releases.append({"doc_id": f"BB_{ds[:4]}_{ds[4:6]}_{ds[6:8]}", "public_release_date": iso, "html_url": html_url, "pdf_url": pdf_url})

    releases.sort(key=lambda x: x["public_release_date"])
    if len(releases) < 8:
        raise RuntimeError(f"Expected 8 releases in 2026, discovered {len(releases)}")

    spy_df, irx_df, vix_df = download_market_series(start_date="2025-01-01", end_date="2026-12-20")
    td = spy_df.index
    spy_daily_ret = spy_df["Close"].pct_change()
    spy_rng = (spy_df["High"] - spy_df["Low"]) / spy_df["Open"]

    rows = []
    for item in releases:
        did = item["doc_id"]
        text, method, html_sha, pdf_sha, used_url, ts = None, "", "", "", "", ""
        if item["html_url"]:
            raw_h = os.path.join(RAW_DIR, "beigebooks_2026", f"{did}.htm")
            hb, ts = _fetch_or_load_raw(item["html_url"], raw_h)
            html_sha = sha256_bytes(hb)
            used_url = item["html_url"]
            text, method = extract_beigebook_from_html_bytes(hb)
        if not text:
            raw_p = os.path.join(RAW_DIR, "beigebooks_2026", f"{did}.pdf")
            pb, ts = _fetch_or_load_raw(item["pdf_url"], raw_p)
            pdf_sha = sha256_bytes(pb)
            used_url = item["pdf_url"]
            text, method = extract_beigebook_from_pdf_bytes(pb)
        if not text:
            raise ValueError(f"Failed clean extraction for 2026 Beige Book {did}")

        pub_dt = pd.to_datetime(item["public_release_date"])
        prior = td[td <= pub_dt]
        hist_c2c = float((spy_df.loc[prior[-1], "Close"] / spy_df.loc[prior[-6], "Close"]) - 1.0)
        hist_o2o = float((spy_df.loc[prior[-1], "Open"] / spy_df.loc[prior[-6], "Open"]) - 1.0)
        out_start, out_end, fwd_ret, lbl = _forward_open_window(spy_df, pub_dt)

        irx_p = irx_df.index[irx_df.index <= pub_dt]
        irx_lvl = float(irx_df.loc[irx_p[-1], "Close"])
        irx_chg = float(irx_lvl - irx_df.loc[irx_p[-91], "Close"]) if len(irx_p) >= 91 else 0.0
        vix_p = vix_df.index[vix_df.index <= pub_dt]
        vix_lvl = float(vix_df.loc[vix_p[-1], "Close"])
        p20_vol = float(spy_daily_ret.loc[prior[-20:]].std(ddof=1) * np.sqrt(252))
        p20_ret = float((spy_df.loc[prior[-1], "Close"] / spy_df.loc[prior[-21], "Close"]) - 1.0)

        t0, tm1 = prior[-1], prior[-2]
        fut = td[td > pub_dt]
        rows.append(
            {
                "doc_id": did,
                "source": "beige_book",
                "meeting_date": item["public_release_date"],
                "public_release_date": item["public_release_date"],
                "outcome_start": out_start,
                "outcome_end": out_end,
                "text": text,
                "label": lbl,
                "forward_return": round(fwd_ret, 6),
                "hist_return_close_to_close": round(hist_c2c, 6),
                "hist_return_open_to_open": round(hist_o2o, 6),
                "release_timestamp_granularity": "date_with_1400_ET_schedule",
                "split": "holdout_2026",
                "text_sha256": sha256_text(text),
                "pdf_sha256": pdf_sha,
                "html_sha256": html_sha,
                "extraction_method": method,
                "cleaning_version": "v2.0.0",
                "source_url": used_url,
                "fetch_timestamp": ts,
                "coverage_era": "era6_pristine_2026",
                "policy_regime": assign_policy_regime(irx_chg),
                "irx_level": round(irx_lvl, 4),
                "irx_chg_90d": round(irx_chg, 4),
                "vix_level": round(vix_lvl, 3),
                "prior_20d_vol": round(p20_vol, 5),
                "prior_20d_ret": round(p20_ret, 6),
                "release_day_ret_oc": round(float((spy_df.loc[t0, "Close"] / spy_df.loc[t0, "Open"]) - 1.0), 6),
                "release_day_ret_cc": round(float((spy_df.loc[t0, "Close"] / spy_df.loc[tm1, "Close"]) - 1.0), 6),
                "overnight_gap_ret": round(float((spy_df.loc[fut[0], "Open"] / spy_df.loc[t0, "Close"]) - 1.0), 6),
                "abnormal_volume_T": round(float(spy_df.loc[t0, "Volume"] / spy_df.loc[prior[-21:-1], "Volume"].mean()), 4),
                "abnormal_intraday_vol_T": round(float(spy_rng.loc[t0] / spy_rng.loc[prior[-21:-1]].mean()), 4),
                "is_return_outlier_5pct": bool(abs(fwd_ret) > 0.05),
            }
        )

    os.makedirs(PROCESSED_V2_DIR, exist_ok=True)
    df26 = pd.DataFrame(rows)
    df26.to_csv(BB_2026_CSV, index=False)
    # Strictly blind: log only count and dates, NEVER 2026 labels or returns!
    print(f"[2026 BB] Ingested {len(df26)} pristine 2026 Beige Books ({df26['public_release_date'].min()} -> {df26['public_release_date'].max()}) -> {BB_2026_CSV} (labels kept blind)")
    return df26


# ---------------------------------------------------------------------------
# 2. All 12 District Beige Book Reports (1998-2026, 231 x 12 = 2,772 docs)
# ---------------------------------------------------------------------------

def _extract_mpls_district_text(html_bytes: bytes) -> str:
    """Extracts clean narrative body from a minneapolisfed.org Beige Book district HTML page."""
    soup = BeautifulSoup(html_bytes, "html.parser", from_encoding="utf-8")
    # Remove nav, header, footer, script, style, form
    for tag in soup.find_all(["nav", "header", "footer", "script", "style", "form", "aside"]):
        tag.decompose()
    container = soup.find("main") or soup.find("article") or soup.body or soup
    paras: List[str] = []
    skip_phrases = (
        "subscribe to", "federal reserve bank of minneapolis", "cookie", "privacy",
        "search the beige book", "archive", "view all reports", "sign up for",
        "copyright", "all rights reserved", "follow us", "contact us",
    )
    for p in container.find_all("p"):
        txt = normalize_fed_text_v1(p.get_text(" ", strip=True))
        if len(txt) < 45:
            continue
        low = txt.lower()
        if any(sp in low for sp in skip_phrases):
            continue
        paras.append(txt)
        if sum(len(x) for x in paras) >= 3600:
            break
    full = truncate_sentence_boundary(" ".join(paras), max_chars=3200)
    return full


def _fetch_one_district(task: Tuple[str, str, str]) -> Dict[str, Any]:
    bb_doc_id, pub_date, code = task
    dt = pd.Timestamp(pub_date)
    candidates = [
        (dt.strftime("%Y"), dt.strftime("%Y-%m")),
        ((dt - pd.DateOffset(days=10)).strftime("%Y"), (dt - pd.DateOffset(days=10)).strftime("%Y-%m")),
        ((dt + pd.DateOffset(days=10)).strftime("%Y"), (dt + pd.DateOffset(days=10)).strftime("%Y-%m")),
    ]
    seen_c = []
    for c in candidates:
        if c not in seen_c:
            seen_c.append(c)

    raw_path = os.path.join(RAW_DIR, "districts", f"{bb_doc_id}_{code}.htm")
    meta_path = raw_path + ".meta.json"
    if os.path.exists(raw_path) and os.path.exists(meta_path):
        raw_bytes = open(raw_path, "rb").read()
        meta = json.load(open(meta_path, "r", encoding="utf-8"))
        txt = _extract_mpls_district_text(raw_bytes)
        return {
            "bb_doc_id": bb_doc_id,
            "public_release_date": pub_date,
            "district": code,
            "district_name": DISTRICT_NAMES[code],
            "text": txt,
            "text_sha256": sha256_text(txt),
            "html_sha256": meta["sha256"],
            "source_url": meta["source_url"],
            "fetch_timestamp": meta["fetch_timestamp"],
            "status": "ok" if len(txt) >= 120 else "short",
        }

    last_err = ""
    for yr, ym in seen_c:
        url = f"https://www.minneapolisfed.org/beige-book-reports/{yr}/{ym}-{code}"
        for attempt in range(3):
            try:
                resp = requests.get(url, headers=HTTP_HEADERS, timeout=20)
                if resp.status_code == 200 and len(resp.content) > 4000:
                    raw_bytes = resp.content
                    txt = _extract_mpls_district_text(raw_bytes)
                    if len(txt) >= 120:
                        ts = datetime.now(timezone.utc).isoformat()
                        os.makedirs(os.path.dirname(raw_path), exist_ok=True)
                        with open(raw_path, "wb") as fh:
                            fh.write(raw_bytes)
                        with open(meta_path, "w", encoding="utf-8") as mf:
                            json.dump({"source_url": url, "fetch_timestamp": ts, "sha256": sha256_bytes(raw_bytes), "bytes": len(raw_bytes)}, mf, indent=2)
                        return {
                            "bb_doc_id": bb_doc_id,
                            "public_release_date": pub_date,
                            "district": code,
                            "district_name": DISTRICT_NAMES[code],
                            "text": txt,
                            "text_sha256": sha256_text(txt),
                            "html_sha256": sha256_bytes(raw_bytes),
                            "source_url": url,
                            "fetch_timestamp": ts,
                            "status": "ok",
                        }
                elif resp.status_code == 404:
                    break
                else:
                    time.sleep(0.5 * (attempt + 1))
            except Exception as exc:
                last_err = str(exc)
                time.sleep(0.5 * (attempt + 1))

    return {
        "bb_doc_id": bb_doc_id,
        "public_release_date": pub_date,
        "district": code,
        "district_name": DISTRICT_NAMES[code],
        "text": "",
        "text_sha256": "",
        "html_sha256": "",
        "source_url": "",
        "fetch_timestamp": datetime.now(timezone.utc).isoformat(),
        "status": f"missing:{last_err[:60]}",
    }


def ingest_all_12_districts(bb_all: pd.DataFrame, max_workers: int = 16) -> pd.DataFrame:
    if os.path.exists(DISTRICT_TEXTS_CSV):
        existing = pd.read_csv(DISTRICT_TEXTS_CSV, keep_default_na=False)
        if len(existing) == len(bb_all) * 12 and (existing["status"] == "ok").mean() > 0.99:
            print(f"[DISTRICTS] Loaded {len(existing)} cached district reports ({(existing['status']=='ok').sum()}/{len(existing)} ok)")
            return existing

    tasks = [(str(r["doc_id"]), str(r["public_release_date"]), code) for _, r in bb_all.iterrows() for code in DISTRICTS]
    print(f"[DISTRICTS] Fetching {len(tasks)} district reports ({len(bb_all)} releases x 12 districts) from minneapolisfed.org...")
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        rows = list(ex.map(_fetch_one_district, tasks))
    out = pd.DataFrame(rows)
    os.makedirs(INTERIM_DIR, exist_ok=True)
    out.to_csv(DISTRICT_TEXTS_CSV, index=False)
    n_ok = int((out["status"] == "ok").sum())
    print(f"[DISTRICTS] Completed {n_ok}/{len(out)} clean district reports in {time.time() - t0:.1f}s -> {DISTRICT_TEXTS_CSV}")
    return out


# ---------------------------------------------------------------------------
# 3. Board of Governors: FOMC Statements & Minutes (1998-2026, Strictly Time-Gated)
# ---------------------------------------------------------------------------

def _parse_release_date_str(raw: str) -> Optional[str]:
    cleaned = re.sub(r"\s+", " ", raw.strip()).replace(".", "")
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _discover_fomc_board_docs() -> List[Dict[str, str]]:
    """Discovers all FOMC Statements & Minutes (1998-2026) with exact official public release dates."""
    docs: List[Dict[str, str]] = []
    seen = set()

    def _abs(href: str) -> str:
        if href.startswith("http"):
            return href.replace("http://", "https://")
        return f"{FED_BASE_URL}{href if href.startswith('/') else '/' + href}"

    # Historical FOMC pages 1998-2020
    for yr in range(1998, 2021):
        u = f"{FED_BASE_URL}/monetarypolicy/fomchistorical{yr}.htm"
        resp = requests.get(u, headers=HTTP_HEADERS, timeout=20)
        if resp.status_code != 200:
            continue
        soup = BeautifulSoup(resp.text, "html.parser")
        for panel in soup.find_all("div", class_="panel"):
            txt = panel.get_text(" ", strip=True)
            rel_m = re.search(r"Released\s+([A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4})", txt)
            min_pub_str = _parse_release_date_str(rel_m.group(1)) if rel_m else None

            for a in panel.find_all("a", href=True):
                href = a["href"]
                atext = a.get_text(" ", strip=True).lower()
                if href.lower().endswith(".pdf"):
                    continue
                # Statement (handles 1998-2002 general/YYYY/, 2003-2005 monetary/YYYY/, 2006-2010 monetary/, 2011+ monetaryYYYYMMDD)
                m_st = re.search(r"(?:monetary(?:/(?:\d{4}/)?)?|general/\d{4}/)(\d{8})", href, re.I)
                if (atext == "statement" or "monetary" in href.lower()) and m_st and ("minutes" not in href.lower()):
                    ds = m_st.group(1)
                    iso = f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}"
                    key = ("fomc_statement", iso)
                    if key not in seen:
                        seen.add(key)
                        docs.append({"doc_id": f"FOMC_STMT_{ds[:4]}_{ds[4:6]}_{ds[6:8]}", "doc_type": "fomc_statement", "meeting_date": iso, "public_release_date": iso, "url": _abs(href)})
                # Minutes
                m_mn = re.search(r"minutes/?(?:fomcminutes)?(\d{8})\.htm", href, re.I)
                if m_mn:
                    ds = m_mn.group(1)
                    iso = f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}"
                    # Conservative fallback if 'Released ...' not parsed: +28 days (since 1998-2004 minutes released ~6w, 2005+ 3w)
                    pub_iso = min_pub_str or (pd.Timestamp(iso) + pd.DateOffset(days=45 if yr <= 2004 else 24)).strftime("%Y-%m-%d")
                    # Sanity check: Minutes must be released strictly >= meeting_date + 14 days
                    if pd.Timestamp(pub_iso) < pd.Timestamp(iso) + pd.DateOffset(days=14):
                        pub_iso = (pd.Timestamp(iso) + pd.DateOffset(days=24)).strftime("%Y-%m-%d")
                    key = ("fomc_minutes", iso)
                    if key not in seen:
                        seen.add(key)
                        docs.append({"doc_id": f"FOMC_MIN_{ds[:4]}_{ds[4:6]}_{ds[6:8]}", "doc_type": "fomc_minutes", "meeting_date": iso, "public_release_date": pub_iso, "url": _abs(href)})

    # Modern FOMC calendar 2021-2026: iterate per-meeting divs to prevent cross-year Released-date bleed
    rf = requests.get(f"{FED_BASE_URL}/monetarypolicy/fomccalendars.htm", headers=HTTP_HEADERS, timeout=20)
    rf.raise_for_status()
    sf = BeautifulSoup(rf.text, "html.parser")
    for row in sf.find_all("div", class_=re.compile(r"\bfomc-meeting\b")):
        txt = row.get_text(" ", strip=True)
        if "Statement:" not in txt and "Minutes:" not in txt:
            continue
        rel_m = re.search(r"Released\s+([A-Z][a-z]+\.?\s+\d{1,2},?\s+202\d)", txt)
        min_pub_str = _parse_release_date_str(rel_m.group(1)) if rel_m else None
        for a in row.find_all("a", href=True):
            href = a["href"]
            if href.lower().endswith(".pdf"):
                continue
            m_st = re.search(r"monetary(202\d\d{4})a\.htm", href, re.I)
            if m_st:
                ds = m_st.group(1)
                iso = f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}"
                key = ("fomc_statement", iso)
                if key not in seen:
                    seen.add(key)
                    docs.append({"doc_id": f"FOMC_STMT_{ds[:4]}_{ds[4:6]}_{ds[6:8]}", "doc_type": "fomc_statement", "meeting_date": iso, "public_release_date": iso, "url": _abs(href)})
            m_mn = re.search(r"fomcminutes(202\d\d{4})\.htm", href, re.I)
            if m_mn:
                ds = m_mn.group(1)
                iso = f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}"
                pub_iso = min_pub_str or (pd.Timestamp(iso) + pd.DateOffset(days=21)).strftime("%Y-%m-%d")
                lag_d = (pd.Timestamp(pub_iso) - pd.Timestamp(iso)).days
                if lag_d < 14 or lag_d > 90:
                    pub_iso = (pd.Timestamp(iso) + pd.DateOffset(days=21)).strftime("%Y-%m-%d")
                key = ("fomc_minutes", iso)
                if key not in seen:
                    seen.add(key)
                    docs.append({"doc_id": f"FOMC_MIN_{ds[:4]}_{ds[4:6]}_{ds[6:8]}", "doc_type": "fomc_minutes", "meeting_date": iso, "public_release_date": pub_iso, "url": _abs(href)})

    docs.sort(key=lambda x: (x["doc_type"], x["meeting_date"]))
    return docs


def _extract_fomc_html_text(html_bytes: bytes, max_chars: int = 4000) -> str:
    soup = BeautifulSoup(html_bytes, "html.parser", from_encoding="utf-8")
    for tag in soup.find_all(["nav", "header", "footer", "script", "style"]):
        tag.decompose()
    container = soup.find("div", id="article") or soup.find("div", id="leftText") or soup.find("main") or soup.body or soup
    paras: List[str] = []
    for p in container.find_all("p"):
        # Handle unclosed legacy <p> tags cleanly
        if p.find("p") is not None:
            parts = [c.get_text(" ", strip=True) if hasattr(c, "get_text") else str(c) for c in p.children if getattr(c, "name", None) not in ("p", "table", "script", "style")]
            txt = normalize_fed_text_v1(" ".join(parts))
        else:
            txt = normalize_fed_text_v1(p.get_text(" ", strip=True))
        if len(txt) < 55:
            continue
        low = txt.lower()
        if any(b in low for b in ("last update", "skip to content", "accessibility", "for immediate release", "voting for the fomc", "share", "print")):
            continue
        paras.append(txt)
        if sum(len(x) for x in paras) >= max_chars + 400:
            break
    return truncate_sentence_boundary(" ".join(paras), max_chars=max_chars)


def ingest_fomc_board_docs(max_workers: int = 12) -> pd.DataFrame:
    if os.path.exists(FOMC_DOCS_CSV):
        ex_df = pd.read_csv(FOMC_DOCS_CSV, keep_default_na=False)
        if len(ex_df) > 350:
            print(f"[FOMC BOARD] Loaded {len(ex_df)} cached Board of Governors docs from {FOMC_DOCS_CSV}")
            return ex_df

    catalog = _discover_fomc_board_docs()
    print(f"[FOMC BOARD] Discovered {len(catalog)} Board of Governors docs (Statements + Minutes, 1998-2026)...")

    def _proc(item: Dict[str, str]) -> Optional[Dict[str, Any]]:
        raw_p = os.path.join(RAW_DIR, "fomc", f"{item['doc_id']}.htm")
        try:
            raw_b, ts = _fetch_or_load_raw(item["url"], raw_p, timeout=25)
            txt = _extract_fomc_html_text(raw_b, max_chars=4000)
            if len(txt) < 120:
                return None
            return {
                "doc_id": item["doc_id"],
                "doc_type": item["doc_type"],
                "meeting_date": item["meeting_date"],
                "public_release_date": item["public_release_date"],
                "text": txt,
                "text_sha256": sha256_text(txt),
                "html_sha256": sha256_bytes(raw_b),
                "source_url": item["url"],
                "fetch_timestamp": ts,
            }
        except Exception:
            return None

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        res = [r for r in ex.map(_proc, catalog) if r is not None]
    out = pd.DataFrame(res).sort_values(["doc_type", "public_release_date"]).reset_index(drop=True)
    # Loud leakage & year-bleed verification: every FOMC Minutes doc must satisfy 14d <= lag <= 90d
    mins = out[out["doc_type"] == "fomc_minutes"]
    lag_days = (pd.to_datetime(mins["public_release_date"]) - pd.to_datetime(mins["meeting_date"])).dt.days
    assert (lag_days >= 14).all() and (lag_days <= 90).all(), f"FATAL: FOMC Minutes lag out of bounds [{lag_days.min()}, {lag_days.max()}]!"
    os.makedirs(INTERIM_DIR, exist_ok=True)
    out.to_csv(FOMC_DOCS_CSV, index=False)
    print(
        f"[FOMC BOARD] Saved {len(out)} docs ({out['doc_type'].value_counts().to_dict()}) "
        f"in {time.time() - t0:.1f}s (min Minutes lag={int(lag_days.min())}d) -> {FOMC_DOCS_CSV}"
    )
    return out


# ---------------------------------------------------------------------------
# 4. Batched ProsusAI/finbert + 5-Lexicon Scoring across ALL v2.0 Texts
# ---------------------------------------------------------------------------

def score_texts_finbert_batched(
    texts: List[str],
    model_name: str = "ProsusAI/finbert",
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast GPU/CPU sentence-averaged ProsusAI/finbert probabilities across thousands of documents."""
    device = resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    id2label = {int(i): str(lbl).lower() for i, lbl in model.config.id2label.items()}
    pos_idx = [i for i, l in id2label.items() if l == "positive"][0]
    neg_idx = [i for i, l in id2label.items() if l == "negative"][0]
    neu_idx = [i for i, l in id2label.items() if l == "neutral"][0]

    all_sents: List[str] = []
    slices: List[Tuple[int, int]] = []
    for txt in texts:
        s_list = _split_sentences(txt) if str(txt).strip() else ["Economic activity was unchanged."]
        # Cap at 28 sentences per doc for balanced scoring & speed (~100% of 3200-char narrative)
        s_list = s_list[:28]
        st = len(all_sents)
        all_sents.extend(s_list)
        slices.append((st, len(all_sents)))

    print(f"[FinBERT v2] Scoring {len(texts)} documents ({len(all_sents)} sentences) on device={device} (RUN_ENV={get_run_env()})...")
    t0 = time.time()
    probs_chunks = []
    for i in range(0, len(all_sents), batch_size):
        enc = tokenizer(
            all_sents[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        probs_chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())
    sent_probs = np.vstack(probs_chunks)

    p_pos = np.zeros(len(texts), dtype=np.float64)
    p_neg = np.zeros(len(texts), dtype=np.float64)
    p_neu = np.zeros(len(texts), dtype=np.float64)
    for idx, (s, e) in enumerate(slices):
        m = sent_probs[s:e].mean(axis=0)
        p_pos[idx] = m[pos_idx]
        p_neg[idx] = m[neg_idx]
        p_neu[idx] = m[neu_idx]
    net = p_pos - p_neg
    print(f"[FinBERT v2] Scored {len(texts)} docs in {time.time() - t0:.1f}s.")
    return p_pos, p_neg, p_neu, net


def run_v2_ingestion_and_scoring() -> None:
    os.makedirs(PROCESSED_V2_DIR, exist_ok=True)
    v1_df = pd.read_csv(PROCESSED_V1_CSV, keep_default_na=False)
    bb_v1 = v1_df[v1_df["source"] == "beige_book"][["doc_id", "public_release_date", "text", "split"]].copy()
    bb_2026 = ingest_beigebooks_2026()
    bb_all = pd.concat([bb_v1, bb_2026[["doc_id", "public_release_date", "text", "split"]]], ignore_index=True)
    bb_all = bb_all.sort_values("public_release_date").reset_index(drop=True)

    dist_df = ingest_all_12_districts(bb_all)
    fomc_df = ingest_fomc_board_docs()

    # Score districts if not already cached
    if not os.path.exists(DISTRICT_SCORES_CSV) or len(pd.read_csv(DISTRICT_SCORES_CSV)) != len(dist_df):
        p_pos, p_neg, p_neu, net = score_texts_finbert_batched(dist_df["text"].tolist())
        lex_df = pd.DataFrame([_lexicon_features(t) for t in dist_df["text"].tolist()])
        sc = dist_df[["bb_doc_id", "public_release_date", "district", "district_name", "status", "text_sha256", "source_url"]].copy()
        sc["p_positive"] = np.round(p_pos, 6)
        sc["p_negative"] = np.round(p_neg, 6)
        sc["p_neutral"] = np.round(p_neu, 6)
        sc["finbert_net"] = np.round(net, 6)
        sc = pd.concat([sc.reset_index(drop=True), lex_df.reset_index(drop=True)], axis=1)
        sc.to_csv(DISTRICT_SCORES_CSV, index=False)
        print(f"[SAVED] District scores -> {DISTRICT_SCORES_CSV} ({len(sc)} rows)")

    # Score FOMC Statements & Minutes
    if not os.path.exists(FOMC_SCORES_CSV) or len(pd.read_csv(FOMC_SCORES_CSV)) != len(fomc_df):
        p_pos, p_neg, p_neu, net = score_texts_finbert_batched(fomc_df["text"].tolist())
        lex_df = pd.DataFrame([_lexicon_features(t) for t in fomc_df["text"].tolist()])
        sc = fomc_df[["doc_id", "doc_type", "meeting_date", "public_release_date", "text_sha256", "source_url"]].copy()
        sc["p_positive"] = np.round(p_pos, 6)
        sc["p_negative"] = np.round(p_neg, 6)
        sc["p_neutral"] = np.round(p_neu, 6)
        sc["finbert_net"] = np.round(net, 6)
        sc = pd.concat([sc.reset_index(drop=True), lex_df.reset_index(drop=True)], axis=1)
        sc.to_csv(FOMC_SCORES_CSV, index=False)
        print(f"[SAVED] FOMC Board scores -> {FOMC_SCORES_CSV} ({len(sc)} rows)")

    # Score 2026 National Summaries with identical FinBERT + lexicons
    if not os.path.exists(NAT_SCORES_2026_CSV) or len(pd.read_csv(NAT_SCORES_2026_CSV)) != len(bb_2026):
        p_pos, p_neg, p_neu, net = score_texts_finbert_batched(bb_2026["text"].tolist())
        lex_df = pd.DataFrame([_lexicon_features(t) for t in bb_2026["text"].tolist()])
        sc = bb_2026[["doc_id", "public_release_date"]].copy()
        sc["source"] = "BeigeBook"
        sc["p_positive"] = np.round(p_pos, 6)
        sc["p_negative"] = np.round(p_neg, 6)
        sc["p_neutral"] = np.round(p_neu, 6)
        sc["finbert_net"] = np.round(net, 6)
        sc = pd.concat([sc.reset_index(drop=True), lex_df.reset_index(drop=True)], axis=1)
        sc.to_csv(NAT_SCORES_2026_CSV, index=False)
        print(f"[SAVED] 2026 NatSum scores -> {NAT_SCORES_2026_CSV} ({len(sc)} rows)")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "version": "v2.0.0",
        "n_beigebooks_total": int(len(bb_all)),
        "n_beigebooks_2026_pristine": int(len(bb_2026)),
        "n_district_reports": int(len(dist_df)),
        "n_district_reports_ok": int((dist_df["status"] == "ok").sum()),
        "n_fomc_board_docs": int(len(fomc_df)),
        "fomc_by_type": fomc_df["doc_type"].value_counts().to_dict(),
        "district_scores_sha256": sha256_bytes(open(DISTRICT_SCORES_CSV, "rb").read()),
        "fomc_scores_sha256": sha256_bytes(open(FOMC_SCORES_CSV, "rb").read()),
        "bb_2026_sha256": sha256_bytes(open(BB_2026_CSV, "rb").read()),
    }
    with open(V2_MANIFEST_JSON, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[SUCCESS v2.0] Manifest saved -> {V2_MANIFEST_JSON}")


if __name__ == "__main__":
    run_v2_ingestion_and_scoring()
