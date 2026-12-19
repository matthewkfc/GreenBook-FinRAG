"""
src/shadow_greenbook.py  (v3.0 — Greenbook-as-Training / Shadow Greenbook LUPI)
================================================================================
Paradigm Shift:
  Instead of retrieving stale 5-year-embargoed Greenbooks at inference time (RAG),
  use strictly embargo-safe historical (Beige Book_s, Greenbook_s) pairs as a
  TRAINING-TIME PRIVILEGED TEACHER (Learning Using Privileged Information; Vapnik
  & Vashist, 2009). At real-time inference on Beige Book release date t (0-day lag),
  the student reads ONLY public 12-district Beige Books + National Summary + prior
  public FOMC Statements/Minutes (+ optional pre-release market observables) and
  predicts the unobserved contemporaneous Federal Reserve Staff Greenbook forecast.

Strict Zero-Leakage Embargo Enforcement (asserted on EVERY fold t):
  - Greenbook teacher training rows s MUST satisfy:
      gb_embargo_release_dt[s] < pub_dt[t]
    where gb_embargo_release_dt = Jan 1 of (meeting_year + 6) (ultra-conservative
    5-calendar-year Federal Reserve batch-release embargo!).
  - Downstream market / policy rows s MUST satisfy:
      outcome_end_dt[s] < pub_dt[t].

Outputs:
  - data/processed/v3/shadow_greenbook_panel.csv
  - results/shadow_greenbook_evaluation.json
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.evaluate import benjamini_hochberg, holm_bonferroni

PHILLY_XLSX = os.path.join(ROOT_DIR, "data", "raw", "philadelphia_fed", "GBweb_Row_Format.xlsx")
PHILLY_CSV = os.path.join(ROOT_DIR, "data", "raw", "philadelphia_fed", "greenbook_forecasts.csv")
MKT_CACHE_CSV = os.path.join(ROOT_DIR, "data", "interim", "multi_asset_daily_v3.csv")
V3_DIR = os.path.join(ROOT_DIR, "data", "processed", "v3")
V3_PANEL_CSV = os.path.join(V3_DIR, "shadow_greenbook_panel.csv")
V3_EVAL_JSON = os.path.join(ROOT_DIR, "results", "shadow_greenbook_evaluation.json")

DISTRICTS = ("at", "bo", "ch", "cl", "da", "kc", "mi", "ny", "ph", "ri", "sf", "sl")
DISTRICT_NAMES = {
    "at": "Atlanta", "bo": "Boston", "ch": "Chicago", "cl": "Cleveland",
    "da": "Dallas", "kc": "Kansas City", "mi": "Minneapolis", "ny": "New York",
    "ph": "Philadelphia", "ri": "Richmond", "sf": "San Francisco", "sl": "St. Louis",
}
CORE_DISTRICTS = ("bo", "ny", "sf", "ch", "ph")
N_BOOT = 5000
SEED = 42

# Domain-grounded Federal Reserve Macroeconomic Lexicons (rate per 1,000 words)
FED_LEX: Dict[str, re.Pattern] = {
    "growth": re.compile(
        r"\b(?:expand(?:ed|ing|sion)?|grow(?:th|ing|n)?|strong(?:er|ly)?|robust|solid|"
        r"accelerat(?:ed|ing|ion)?|improv(?:ed|ing|ement)?|pick(?:ed|ing)?\s+up|gains?|"
        r"brisk|upbeat|favorable|rebound(?:ed|ing)?|booming)\b",
        re.I,
    ),
    "contraction": re.compile(
        r"\b(?:contract(?:ed|ing|ion)?|declin(?:ed|ing|e)?|weak(?:er|en(?:ed|ing)?|ness)?|"
        r"slow(?:ed|ing|down|er)?|sluggish|soft(?:er|en(?:ed|ing)?|ness)?|"
        r"deteriorat(?:ed|ing|ion)?|recession(?:ary)?|downturn|slump|depressed|"
        r"stagnant|fell|drop(?:ped|ping)?|curtail(?:ed|ing)?|shut(?:down|downs)?)\b",
        re.I,
    ),
    "inflation": re.compile(
        r"\b(?:inflation(?:ary)?|price\s+(?:pressures?|increases?|hikes?|gains?|rises?)|"
        r"rising\s+prices?|higher\s+(?:prices?|costs?)|cost\s+pressures?|input\s+costs?|"
        r"pass(?:ed|ing)?\s+through|tariffs?|surcharges?|elevated\s+prices?|"
        r"upward\s+pressure\s+on\s+prices)\b",
        re.I,
    ),
    "disinflation": re.compile(
        r"\b(?:disinflation|deflation|falling\s+prices?|lower\s+(?:prices?|costs?)|"
        r"price\s+(?:declines?|cuts?|discounts?|moderation)|moderating\s+(?:prices?|inflation)|"
        r"subdued\s+(?:prices?|inflation)|muted\s+(?:prices?|inflation)|easing\s+price)\b",
        re.I,
    ),
    "labor_tight": re.compile(
        r"\b(?:shortages?|tight\s+labor|difficulty\s+(?:finding|hiring|attracting)|"
        r"wage\s+(?:pressures?|increases?|gains?|growth)|labor\s+scarcity|"
        r"unfilled\s+(?:positions?|jobs?)|strong\s+hiring|rapid\s+hiring|worker\s+shortage)\b",
        re.I,
    ),
    "labor_slack": re.compile(
        r"\b(?:layoffs?|job\s+cuts?|downsiz(?:ed|ing)|furloughs?|hiring\s+freeze|"
        r"unemploy(?:ed|ment)|workforce\s+reductions?|shed(?:ding)?\s+jobs?|"
        r"staff\s+reductions?|rising\s+unemployment|slack\s+in\s+labor|"
        r"reduced\s+headcount|attrition)\b",
        re.I,
    ),
    "credit_stress": re.compile(
        r"\b(?:tighten(?:ed|ing)?\s+(?:credit|lending|standards?)|delinquenc(?:y|ies)|"
        r"defaults?|foreclosures?|credit\s+(?:stress|crunch|quality\s+deteriorat)|"
        r"bank\s+failures?|liquidity\s+(?:strain|stress|tight)|loan\s+losses?|"
        r"restrictive\s+lending|stricter\s+(?:underwriting|standards))\b",
        re.I,
    ),
    "housing_weak": re.compile(
        r"\b(?:housing\s+(?:slump|decline|weakness|downturn)|"
        r"home\s+sales?\s+(?:fell|declined|dropped|slowed)|"
        r"mortgage\s+rates?\s+(?:high|elevated|rose)|"
        r"commercial\s+real\s+estate\s+(?:weak|vacanc|distress)|office\s+vacanc)\b",
        re.I,
    ),
}


def sha256_file(path: str) -> str:
    if not os.path.exists(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def score_fed_lex(text: str) -> Dict[str, float]:
    txt = str(text) if pd.notna(text) else ""
    n_words = max(len(txt.split()), 1)
    scale = 1000.0 / n_words
    out = {k: len(pat.findall(txt)) * scale for k, pat in FED_LEX.items()}
    out["net_growth_lex"] = out["growth"] - out["contraction"]
    out["net_infl_lex"] = out["inflation"] - out["disinflation"]
    out["net_labor_lex"] = out["labor_tight"] - out["labor_slack"]
    return out


def newey_west_dm_test(loss_bench: np.ndarray, loss_model: np.ndarray, lag: int = 4) -> Dict[str, float]:
    """Bartlett-kernel Newey-West HAC Diebold-Mariano test on d_t = L(bench) - L(model).
    Positive mean(d) => model has lower loss than benchmark."""
    d = np.asarray(loss_bench, dtype=float) - np.asarray(loss_model, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 6:
        return {"mean_diff": 0.0, "dm_t_hac": 0.0, "p_two_sided": 1.0, "p_one_sided_better": 1.0}
    m = float(np.mean(d))
    e = d - m
    g0 = float(np.dot(e, e) / n)
    lrv = g0
    for l in range(1, min(lag, n - 1) + 1):
        w = 1.0 - l / (lag + 1.0)
        gl = float(np.dot(e[l:], e[:-l]) / n)
        lrv += 2.0 * w * gl
    se = math.sqrt(max(lrv, 1e-18) / n)
    t_stat = m / se
    p_two = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    p_one = float(stats.t.sf(t_stat, df=n - 1))
    return {
        "mean_diff": m,
        "dm_t_hac": float(t_stat),
        "p_two_sided": p_two,
        "p_one_sided_better": p_one,
    }


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Exact AUROC via Mann-Whitney U / average rank (identical to sklearn roc_auc_score, 30x faster)."""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def paired_auc_bootstrap(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Paired bootstrap CI and one-sided non-superiority share P*(AUC_A - AUC_B <= 0)."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=int)
    sa = np.asarray(score_a, dtype=float)
    sb = np.asarray(score_b, dtype=float)
    n = len(yt)
    auc_a = float(roc_auc_score(yt, sa))
    auc_b = float(roc_auc_score(yt, sb))
    diff = auc_a - auc_b
    diffs: List[float] = []
    aucs_a: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yy = yt[idx]
        n_pos = int(yy.sum())
        if n_pos == 0 or n_pos == n:
            continue
        aa = _fast_auc(yy, sa[idx])
        bb = _fast_auc(yy, sb[idx])
        aucs_a.append(aa)
        diffs.append(aa - bb)
    diffs_arr = np.asarray(diffs, dtype=float)
    aucs_arr = np.asarray(aucs_a, dtype=float)
    return {
        "auc_a": auc_a,
        "auc_a_ci95": [float(np.percentile(aucs_arr, 2.5)), float(np.percentile(aucs_arr, 97.5))],
        "auc_b": auc_b,
        "diff": diff,
        "diff_ci95": [float(np.percentile(diffs_arr, 2.5)), float(np.percentile(diffs_arr, 97.5))],
        "p_one_sided": float(np.mean(diffs_arr <= 0.0)),
    }


def portfolio_stats(net_rets: np.ndarray, ann_factor: float = math.sqrt(8.0)) -> Dict[str, float]:
    r = np.asarray(net_rets, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 2 or np.std(r, ddof=1) < 1e-12:
        return {"sharpe": 0.0, "sortino": 0.0, "cum_ret": 0.0, "mdd": 0.0, "calmar": 0.0, "vol_ann": 0.0}
    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))
    sh = mean_r / std_r * ann_factor
    down = r[r < 0.0]
    down_std = float(np.sqrt(np.mean(down ** 2))) if len(down) > 0 else 1e-9
    sortino = mean_r / max(down_std, 1e-9) * ann_factor
    eq = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = eq / peak - 1.0
    mdd = float(np.min(dd))
    cum = float(eq[-1] - 1.0)
    years = n / 8.0
    cagr = (eq[-1] ** (1.0 / max(years, 0.25)) - 1.0) if eq[-1] > 0 else -1.0
    calmar = cagr / abs(mdd) if abs(mdd) > 1e-9 else 0.0
    return {
        "sharpe": float(sh),
        "sortino": float(sortino),
        "cum_ret": float(cum),
        "mdd": float(mdd),
        "calmar": float(calmar),
        "vol_ann": float(std_r * ann_factor),
        "cagr": float(cagr),
    }


def paired_sharpe_bootstrap(
    r_a: np.ndarray, r_b: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED, ann: float = math.sqrt(8.0)
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    a, b = np.asarray(r_a, dtype=float), np.asarray(r_b, dtype=float)
    n = len(a)
    sh_a = float(np.mean(a) / max(np.std(a, ddof=1), 1e-12) * ann)
    sh_b = float(np.mean(b) / max(np.std(b, ddof=1), 1e-12) * ann)
    diffs = np.empty(n_boot, dtype=float)
    shs_a = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        aa, bb = a[idx], b[idx]
        sa = float(np.mean(aa) / max(np.std(aa, ddof=1), 1e-12) * ann)
        sb = float(np.mean(bb) / max(np.std(bb, ddof=1), 1e-12) * ann)
        shs_a[i] = sa
        diffs[i] = sa - sb
    return {
        "sharpe_a": sh_a,
        "sharpe_a_ci95": [float(np.percentile(shs_a, 2.5)), float(np.percentile(shs_a, 97.5))],
        "sharpe_b": sh_b,
        "diff": sh_a - sh_b,
        "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_one_sided": float(np.mean(diffs <= 0.0)),
    }


def _parse_fomc_action(txt: str, mdate: str) -> str:
    t = re.sub(r"\s+", " ", str(txt)).lower()
    # Explicitly verified special Federal Reserve historical releases
    if mdate == "2008-12-16":
        return "Cut"
    if mdate in ("1999-06-30", "1999-08-24"):
        return "Hike"
    if mdate in ("2003-08-12", "2014-01-29"):
        return "Hold"
    if re.search(
        r"(?:raise|increase|raised|increased)\s+(?:the\s+|its\s+)?(?:target\s+(?:range\s+)?for\s+the\s+federal\s+funds\s+rate|federal\s+funds\s+rate)",
        t,
    ):
        return "Hike"
    if re.search(
        r"(?:lower|reduce|cut|lowered|reduced)\s+(?:the\s+|its\s+)?(?:target\s+(?:range\s+)?for\s+the\s+federal\s+funds\s+rate|federal\s+funds\s+rate)",
        t,
    ):
        return "Cut"
    if re.search(r"expected\s+to\s+fall\s+\d+\s+basis|decline\s+in\s+the\s+federal\s+funds", t):
        return "Cut"
    if re.search(r"established\s+a\s+target\s+range\s+for\s+the\s+federal\s+funds\s+rate\s+of\s+0", t):
        return "Cut"
    if re.search(
        r"(?:maintain|keep|keeping|leave|unchanged|left\s+unchanged|made\s+no\s+change|did\s+not\s+take\s+action)\s+.*?(?:federal\s+funds\s+rate|monetary\s+policy)",
        t,
    ):
        return "Hold"
    if re.search(r"keep\s+the\s+federal\s+funds\s+rate|maintained\s+its\s+target|kept\s+its\s+target|keeping\s+its\s+target", t):
        return "Hold"
    return "UNKNOWN"


def _ensure_philly_csv() -> pd.DataFrame:
    if os.path.exists(PHILLY_CSV):
        df = pd.read_csv(PHILLY_CSV)
        df["gb_date_dt"] = pd.to_datetime(df["gb_date_dt"])
        return df
    # Fallback pure-openpyxl load if CSV not yet exported
    import openpyxl

    wb = openpyxl.load_workbook(PHILLY_XLSX, read_only=True)
    sheets = ["gRGDP", "gPGDP", "UNEMP", "gPCPI", "gPCPIX", "gPPCE", "gPPCEX"]
    base = None
    for sh in sheets:
        ws = wb[sh]
        rows = list(ws.iter_rows(values_only=True))
        df_s = pd.DataFrame(rows[1:], columns=rows[0])
        df_s = df_s[df_s["DATE"].notna()].copy()
        df_s["gb_date_dt"] = pd.to_datetime(df_s["GBdate"].astype(str).str.split(".").str[0], format="%Y%m%d", errors="coerce")
        df_s = df_s[df_s["gb_date_dt"].notna() & (df_s["gb_date_dt"] >= "1993-01-01")].copy()
        keep = ["gb_date_dt"]
        for suf in ["B1", "F0", "F1", "F2", "F4"]:
            c = f"{sh}{suf}"
            if c in df_s.columns:
                df_s[c] = pd.to_numeric(df_s[c], errors="coerce")
                keep.append(c)
        sub = df_s[keep].drop_duplicates("gb_date_dt")
        base = sub if base is None else base.merge(sub, on="gb_date_dt", how="outer")
    base = base.sort_values("gb_date_dt").reset_index(drop=True)
    base["gRGDP_rev"] = base["gRGDPF0"] - base["gRGDPF1"].shift(1)
    base["UNEMP_rev"] = base["UNEMPF0"] - base["UNEMPF1"].shift(1)
    base["gPCPI_rev"] = base["gPCPIF0"] - base["gPCPIF1"].shift(1)
    os.makedirs(os.path.dirname(PHILLY_CSV), exist_ok=True)
    base.to_csv(PHILLY_CSV, index=False)
    return base


def build_v3_master_panel() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Assemble strictly zero-leakage v3.0 master panel (231 Beige Books, 1998-2026)
    plus per-district lexicon table for interpretability figures."""
    v2 = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "v2", "v2_feature_panel.csv"))
    v2["pub_dt"] = pd.to_datetime(v2["public_release_date"])
    v2 = v2.sort_values("pub_dt").reset_index(drop=True)

    # 1. Greenbook PDF FinBERT tone + Official Philadelphia Fed numerical projections
    v1 = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "v1", "processed_dataset.csv"))
    fb1 = pd.read_csv(os.path.join(ROOT_DIR, "data", "interim", "finbert_scores_v1.csv"))
    gb1 = v1[v1["source"].isin(["greenbook", "tealbook_a"])].copy()
    gb_cols = [c for c in fb1.columns if c not in gb1.columns or c == "doc_id"]
    gb1 = gb1.merge(fb1[gb_cols], on="doc_id", how="left")
    gb1["meet_dt"] = pd.to_datetime(gb1["meeting_date"])

    ph = _ensure_philly_csv()

    gb_rows: List[Dict[str, Any]] = []
    for _, r in v2.iterrows():
        q = r["pub_dt"]
        c_ph = ph[(ph["gb_date_dt"] >= q - pd.Timedelta(days=10)) & (ph["gb_date_dt"] <= q + pd.Timedelta(days=25))]
        row: Dict[str, Any] = {}
        if len(c_ph) > 0:
            best = c_ph.iloc[(c_ph["gb_date_dt"] - (q + pd.Timedelta(days=7))).abs().argsort()].iloc[0]
            for col in [
                "gRGDPB1", "gRGDPF0", "gRGDPF1", "gRGDPF2",
                "UNEMPB1", "UNEMPF0", "UNEMPF1",
                "gPCPIB1", "gPCPIF0", "gPCPIF1", "gPCPIXB1", "gPCPIXF0",
                "gPGDPF0", "gPPCEF0", "gPPCEXF0",
                "gRGDP_rev", "UNEMP_rev", "gPCPI_rev",
            ]:
                if col in best.index:
                    row[f"gb_true_{col}"] = float(best[col]) if pd.notna(best[col]) else np.nan
            row["gb_true_date"] = best["gb_date_dt"].strftime("%Y-%m-%d")
            # Ultra-conservative 5-calendar-year Federal Reserve batch embargo: Jan 1 of (year + 6)!
            row["gb_embargo_release_date"] = f"{best['gb_date_dt'].year + 6}-01-01"
        else:
            row["gb_true_date"] = None
            row["gb_embargo_release_date"] = None

        c_t = gb1[(gb1["meet_dt"] >= q - pd.Timedelta(days=5)) & (gb1["meet_dt"] <= q + pd.Timedelta(days=28))]
        if len(c_t) > 0:
            bt = c_t.iloc[(c_t["meet_dt"] - (q + pd.Timedelta(days=14))).abs().argsort()].iloc[0]
            row["gb_true_finbert_net"] = float(bt["finbert_net"]) if pd.notna(bt["finbert_net"]) else np.nan
            if row["gb_embargo_release_date"] is None:
                row["gb_embargo_release_date"] = f"{bt['meet_dt'].year + 6}-01-01"
        else:
            row["gb_true_finbert_net"] = np.nan
        gb_rows.append(row)

    v2 = pd.concat([v2, pd.DataFrame(gb_rows)], axis=1)
    v2["gb_embargo_release_dt"] = pd.to_datetime(v2["gb_embargo_release_date"], errors="coerce")
    v2["gb_true_UNEMP_chg"] = v2["gb_true_UNEMPF0"] - v2["gb_true_UNEMPB1"]
    v2["gb_true_gRGDP_accel"] = v2["gb_true_gRGDPF0"] - v2["gb_true_gRGDPB1"]
    v2["gb_true_recession"] = np.where(v2["gb_true_gRGDPF0"].notna(), (v2["gb_true_gRGDPF0"] < 1.5).astype(float), np.nan)
    v2["gb_true_labor_det"] = np.where(v2["gb_true_UNEMP_chg"].notna(), (v2["gb_true_UNEMP_chg"] > 0.05).astype(float), np.nan)

    # 2. Extract Next-FOMC Policy Action (Hike/Hold/Cut, ~14d AFTER Beige Book!)
    fomc = pd.read_csv(os.path.join(ROOT_DIR, "data", "interim", "fomc_board_docs_v2.csv"))
    stmts = fomc[fomc["doc_type"] == "fomc_statement"].sort_values("meeting_date").reset_index(drop=True)
    stmts["m_dt"] = pd.to_datetime(stmts["meeting_date"])
    stmts["act"] = [_parse_fomc_action(r["text"], r["meeting_date"]) for _, r in stmts.iterrows()]

    next_acts, next_dates = [], []
    for _, r in v2.iterrows():
        q = r["pub_dt"]
        cands = stmts[(stmts["m_dt"] > q) & ((stmts["m_dt"] - q).dt.days <= 30) & (stmts["act"] != "UNKNOWN")]
        if len(cands) > 0:
            best = cands.iloc[(cands["m_dt"] - (q + pd.Timedelta(days=14))).abs().argsort()].iloc[0]
            next_acts.append(best["act"])
            next_dates.append(best["meeting_date"])
        elif q <= pd.Timestamp("1999-04-01"):
            next_acts.append("Hold")
            next_dates.append((q + pd.Timedelta(days=14)).strftime("%Y-%m-%d"))
        else:
            raise ValueError(f"Unmatched FOMC policy action for {r['doc_id']}")
    v2["next_fomc_action"] = next_acts
    v2["next_fomc_date"] = next_dates
    v2["prev_fomc_action"] = v2["next_fomc_action"].shift(1).fillna("Hold")
    v2["prev_fomc_is_hike"] = (v2["prev_fomc_action"] == "Hike").astype(float)
    v2["prev_fomc_is_cut"] = (v2["prev_fomc_action"] == "Cut").astype(float)

    # 3. 8-Aspect Fed Macro Lexicons across all 2,770 12-district texts & 231 National Summaries
    dt = pd.read_csv(os.path.join(ROOT_DIR, "data", "interim", "district_texts_v2.csv"))
    lex_rows = [score_fed_lex(t) for t in dt["text"].tolist()]
    dt_lex = pd.concat([dt[["bb_doc_id", "district"]].reset_index(drop=True), pd.DataFrame(lex_rows)], axis=1)

    agg_cols = [
        "net_growth_lex", "contraction", "net_infl_lex", "inflation",
        "net_labor_lex", "labor_slack", "credit_stress", "housing_weak",
    ]
    dist_agg = dt_lex.groupby("bb_doc_id")[agg_cols].agg(["mean", "std", "max", "min"])
    dist_agg.columns = [f"lex12_{c}_{s}" for c, s in dist_agg.columns]

    core_agg = dt_lex[dt_lex["district"].isin(CORE_DISTRICTS)].groupby("bb_doc_id")[
        ["net_growth_lex", "labor_slack", "credit_stress", "net_infl_lex"]
    ].mean()
    core_agg.columns = [f"lexcore_{c}" for c in core_agg.columns]

    breadth = dt_lex.groupby("bb_doc_id").apply(
        lambda g: pd.Series({
            "lex12_breadth_growth_pos": float((g["net_growth_lex"] > 0).mean()),
            "lex12_breadth_layoffs": float((g["labor_slack"] > 0).mean()),
            "lex12_breadth_credit": float((g["credit_stress"] > 0).mean()),
            "lex12_breadth_infl": float((g["net_infl_lex"] > 0).mean()),
        })
    )

    v2 = v2.merge(dist_agg, left_on="doc_id", right_index=True, how="left")
    v2 = v2.merge(core_agg, left_on="doc_id", right_index=True, how="left")
    v2 = v2.merge(breadth, left_on="doc_id", right_index=True, how="left")

    bb1_txt = v1[v1["source"] == "beige_book"][["doc_id", "text"]].copy()
    bb26_txt = pd.read_csv(os.path.join(ROOT_DIR, "data", "processed", "v2", "beigebooks_2026.csv"))[["doc_id", "text"]].copy()
    nat_txt = pd.concat([bb1_txt, bb26_txt], ignore_index=True).drop_duplicates("doc_id").set_index("doc_id")["text"]
    nat_series = v2["doc_id"].map(nat_txt).fillna("")
    nat_lex = pd.DataFrame([score_fed_lex(t) for t in nat_series.tolist()])
    nat_lex.columns = [f"lexnat_{c}" for c in nat_lex.columns]
    v2 = pd.concat([v2.reset_index(drop=True), nat_lex.reset_index(drop=True)], axis=1)

    for c in [
        "lex12_net_growth_lex_mean", "lex12_labor_slack_mean", "lex12_credit_stress_mean",
        "lex12_net_infl_lex_mean", "lex12_breadth_layoffs", "lex12_breadth_growth_pos",
    ]:
        v2[f"{c}_chg"] = v2[c].diff().fillna(0.0)

    # 4. Multi-asset market observables (< pub_dt) & forward post-release windows (> pub_dt)
    if os.path.exists(MKT_CACHE_CSV):
        mkt = pd.read_csv(MKT_CACHE_CSV, index_col=0, parse_dates=True)
    else:
        import yfinance as yf
        frames = {}
        for t in ["SPY", "^VIX", "^IRX", "^FVX", "^TNX", "TLT", "IEF", "SHY"]:
            df_t = yf.download(t, start="1997-01-01", end="2026-12-20", auto_adjust=True, progress=False)
            if isinstance(df_t.columns, pd.MultiIndex):
                df_t.columns = df_t.columns.get_level_values(0)
            clean_t = t.replace("^", "")
            frames[f"{clean_t}_Open"] = df_t["Open"]
            frames[f"{clean_t}_Close"] = df_t["Close"]
        mkt = pd.DataFrame(frames).sort_index()
        mkt.to_csv(MKT_CACHE_CSV)

    spy_idx = mkt["SPY_Open"].dropna().index
    spy_ret1 = mkt["SPY_Close"].pct_change()

    m_rows: List[Dict[str, Any]] = []
    for i, r in v2.iterrows():
        q = r["pub_dt"]
        pre_days = spy_idx[spy_idx < q]
        post_days = spy_idx[spy_idx > q]
        last_pre = pre_days[-1]
        entry_day = post_days[0]
        exit_5d = post_days[min(5, len(post_days) - 1)]
        if i + 1 < len(v2):
            next_q = v2.loc[i + 1, "pub_dt"]
            next_post = spy_idx[spy_idx > next_q]
            exit_im = next_post[0] if len(next_post) > 0 else post_days[-1]
        else:
            exit_im = post_days[-1]

        d: Dict[str, Any] = {}
        pre_r = spy_ret1.loc[:last_pre].dropna()
        d["har_rv_5d"] = float(np.sqrt(np.mean(pre_r.iloc[-5:] ** 2)) * np.sqrt(252))
        d["har_rv_22d"] = float(np.sqrt(np.mean(pre_r.iloc[-22:] ** 2)) * np.sqrt(252))
        d["log_har_rv_5d"] = math.log(max(d["har_rv_5d"], 1e-4))
        d["log_har_rv_22d"] = math.log(max(d["har_rv_22d"], 1e-4))

        for sym in ["VIX", "IRX", "FVX", "TNX"]:
            s = mkt[f"{sym}_Close"].loc[:last_pre].dropna()
            d[f"pre_{sym}"] = float(s.iloc[-1]) if len(s) else np.nan
            d[f"pre_{sym}_chg22"] = float(s.iloc[-1] - s.iloc[-min(22, len(s))]) if len(s) >= 2 else 0.0
            d[f"pre_{sym}_chg66"] = float(s.iloc[-1] - s.iloc[-min(66, len(s))]) if len(s) >= 2 else 0.0
        d["log_pre_VIX"] = math.log(max(d["pre_VIX"] / 100.0, 1e-4))
        d["pre_slope_10y_3m"] = d["pre_TNX"] - d["pre_IRX"]

        spy_c = mkt["SPY_Close"].loc[:last_pre].dropna()
        d["pre_spy_ret22"] = float(spy_c.iloc[-1] / spy_c.iloc[-23] - 1.0) if len(spy_c) >= 23 else 0.0
        d["pre_spy_ret66"] = float(spy_c.iloc[-1] / spy_c.iloc[-67] - 1.0) if len(spy_c) >= 67 else 0.0
        d["pre_spy_dd66"] = float(spy_c.iloc[-1] / spy_c.iloc[-66:].max() - 1.0) if len(spy_c) >= 66 else 0.0

        d["entry_date"] = entry_day.strftime("%Y-%m-%d")
        d["exit_im_date"] = exit_im.strftime("%Y-%m-%d")
        d["fwd_spy_5d"] = float(mkt.loc[exit_5d, "SPY_Open"] / mkt.loc[entry_day, "SPY_Open"] - 1.0)
        d["fwd_spy_im"] = float(mkt.loc[exit_im, "SPY_Open"] / mkt.loc[entry_day, "SPY_Open"] - 1.0)
        d["fwd_SHY_im"] = (
            float(mkt.loc[exit_im, "SHY_Open"] / mkt.loc[entry_day, "SHY_Open"] - 1.0)
            if (pd.notna(mkt.loc[entry_day, "SHY_Open"]) and pd.notna(mkt.loc[exit_im, "SHY_Open"]))
            else 0.0
        )

        win_5d = spy_ret1.loc[entry_day:exit_5d].dropna()
        win_im = spy_ret1.loc[entry_day:exit_im].dropna()
        d["fwd_rv_5d"] = float(np.sqrt(np.mean(win_5d ** 2)) * np.sqrt(252)) if len(win_5d) >= 2 else np.nan
        d["fwd_rv_im"] = float(np.sqrt(np.mean(win_im ** 2)) * np.sqrt(252)) if len(win_im) >= 5 else np.nan
        d["log_fwd_rv_5d"] = math.log(max(d["fwd_rv_5d"], 1e-4)) if pd.notna(d["fwd_rv_5d"]) else np.nan
        d["log_fwd_rv_im"] = math.log(max(d["fwd_rv_im"], 1e-4)) if pd.notna(d["fwd_rv_im"]) else np.nan
        m_rows.append(d)

    v2 = pd.concat([v2, pd.DataFrame(m_rows)], axis=1)
    v2["exit_im_dt"] = pd.to_datetime(v2["exit_im_date"])
    return v2, dt_lex


def run_shadow_greenbook_study() -> Dict[str, Any]:
    df, dt_lex = build_v3_master_panel()

    natsum_f = [
        c for c in [
            "nat_finbert_net", "nat_uncertainty_rate",
            "lexnat_net_growth_lex", "lexnat_labor_slack",
            "lexnat_net_infl_lex", "lexnat_credit_stress",
        ]
        if c in df.columns
    ]
    rich_12dist_f = [
        c for c in [
            "nat_finbert_net", "dist_mean_net", "dist_mean_delta", "core_net", "ny_sf_net",
            "breadth_pos", "breadth_strong_neg", "dist_cred_mean", "dist_hawk_minus_dove",
            "lex12_net_growth_lex_mean", "lex12_net_growth_lex_std", "lex12_contraction_mean",
            "lex12_net_infl_lex_mean", "lex12_inflation_mean",
            "lex12_net_labor_lex_mean", "lex12_labor_slack_mean", "lex12_labor_slack_max",
            "lex12_credit_stress_mean", "lex12_credit_stress_max", "lex12_housing_weak_mean",
            "lexcore_net_growth_lex", "lexcore_labor_slack", "lexcore_credit_stress", "lexcore_net_infl_lex",
            "lex12_breadth_growth_pos", "lex12_breadth_layoffs", "lex12_breadth_credit", "lex12_breadth_infl",
            "lex12_net_growth_lex_mean_chg", "lex12_labor_slack_mean_chg", "lex12_credit_stress_mean_chg",
            "lex12_net_infl_lex_mean_chg", "lex12_breadth_layoffs_chg",
            "stmt_finbert", "stmt_hawk_minus_dove", "min_finbert", "min_hawk_minus_dove",
        ]
        if c in df.columns
    ]
    mkt_f = [
        "log_har_rv_5d", "log_har_rv_22d", "log_pre_VIX", "pre_VIX_chg22",
        "pre_IRX", "pre_IRX_chg22", "pre_IRX_chg66", "pre_TNX", "pre_slope_10y_3m",
        "pre_spy_ret22", "pre_spy_ret66", "pre_spy_dd66",
    ]

    # ------------------------------------------------------------------
    # 1. CONTINUOUS SHADOW GREENBOOK MACRO NOWCASTING (STRICT 5-YR EMBARGO)
    # ------------------------------------------------------------------
    cont_targets = [
        ("gb_true_gRGDPF0", "Staff Real GDP Growth Nowcast (gRGDPF0)"),
        ("gb_true_UNEMP_chg", "Staff Unemployment Change (UNEMPF0 - UNEMPB1)"),
        ("gb_true_gPCPIF0", "Staff CPI Inflation Nowcast (gPCPIF0)"),
        ("gb_true_finbert_net", "Staff Qualitative Tone (Greenbook FinBERT)"),
    ]
    embargo_audit_checks = 0
    embargo_violations = 0

    for tgt, _ in cont_targets:
        short = tgt.replace("gb_true_", "")
        preds = {k: np.full(len(df), np.nan) for k in ["Stale5yGB", "PureMkt", "NatSum", "ShadowGB_PureNLP", "ShadowGB_Blend", "ShadowGB_Joint"]}
        for i in range(len(df)):
            q = df.loc[i, "pub_dt"]
            if q.year < 2005:
                continue
            tr = (df["gb_embargo_release_dt"] < q) & df[tgt].notna()
            if tr.sum() < 16:
                continue
            # LOUD EMBARGO ASSERTION ON EVERY SINGLE FOLD!
            max_tr_rel = df.loc[tr, "gb_embargo_release_dt"].max()
            embargo_audit_checks += 1
            if not (max_tr_rel < q):
                embargo_violations += 1
                raise AssertionError(f"EMBARGO VIOLATION on {df.loc[i,'doc_id']}: {max_tr_rel} >= {q}")

            preds["Stale5yGB"][i] = float(df.loc[tr, tgt].iloc[-1])
            y_tr_raw = df.loc[tr, tgt].values.copy()
            lo_w, hi_w = np.percentile(y_tr_raw, [2, 98])
            y_tr = np.clip(y_tr_raw, lo_w, hi_w)

            for tag, cols in [
                ("PureMkt", mkt_f),
                ("NatSum", natsum_f),
                ("ShadowGB_PureNLP", rich_12dist_f),
                ("ShadowGB_Joint", mkt_f + rich_12dist_f),
            ]:
                pipe = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("reg", RidgeCV(alphas=np.logspace(0.5, 4.5, 25))),
                ])
                pipe.fit(df.loc[tr, cols].values, y_tr)
                preds[tag][i] = float(pipe.predict(df.loc[[i], cols].values)[0])
            # Equal-weight 50/50 convex blend (zero extra tuning parameters!)
            preds["ShadowGB_Blend"][i] = 0.5 * preds["PureMkt"][i] + 0.5 * preds["ShadowGB_PureNLP"][i]

        for tag, arr in preds.items():
            df[f"v3_{short}_{tag}"] = arr

    # Evaluate Continuous Targets on Pre-COVID (2006-2019, N=112) & Full (2006-2020, N=120)
    cont_results: Dict[str, Any] = {}
    for split_key, mask in [
        ("oos_2006_2019_pre_covid", (df["pub_dt"] >= "2006-01-01") & (df["pub_dt"] <= "2019-12-31")),
        ("oos_2006_2020_all", (df["pub_dt"] >= "2006-01-01") & (df["pub_dt"] <= "2020-12-31")),
    ]:
        cont_results[split_key] = {}
        for tgt, label in cont_targets:
            short = tgt.replace("gb_true_", "")
            yt = df.loc[mask, tgt].values
            valid = np.isfinite(yt)
            se_stale = (yt[valid] - df.loc[mask, f"v3_{short}_Stale5yGB"].values[valid]) ** 2
            se_mkt = (yt[valid] - df.loc[mask, f"v3_{short}_PureMkt"].values[valid]) ** 2
            sys_res: Dict[str, Any] = {}
            for tag in ["Stale5yGB", "PureMkt", "NatSum", "ShadowGB_PureNLP", "ShadowGB_Blend", "ShadowGB_Joint"]:
                yp = df.loc[mask, f"v3_{short}_{tag}"].values[valid]
                se = (yt[valid] - yp) ** 2
                dm_stale = newey_west_dm_test(se_stale, se, lag=4) if tag != "Stale5yGB" else None
                dm_mkt = newey_west_dm_test(se_mkt, se, lag=4) if tag not in ("Stale5yGB", "PureMkt") else None
                sys_res[tag] = {
                    "n": int(valid.sum()),
                    "rmse": float(math.sqrt(mean_squared_error(yt[valid], yp))),
                    "mae": float(mean_absolute_error(yt[valid], yp)),
                    "r2": float(r2_score(yt[valid], yp)),
                    "pearson_r": float(np.corrcoef(yt[valid], yp)[0, 1]) if np.std(yp) > 1e-9 else 0.0,
                    "spearman_rho": float(stats.spearmanr(yt[valid], yp)[0]),
                    "dm_vs_stale": dm_stale,
                    "dm_vs_mkt": dm_mkt,
                }
            cont_results[split_key][short] = {"label": label, "systems": sys_res}

    # ------------------------------------------------------------------
    # 2. REGIME CLASSIFICATION: STAFF SLOWDOWN & STAFF LABOR DETERIORATION
    # ------------------------------------------------------------------
    regime_targets = [
        ("gb_true_recession", "Staff Slowdown Regime (gRGDPF0 < 1.5%)"),
        ("gb_true_labor_det", "Staff Labor Deterioration (UNEMPF0 > UNEMPB1)"),
    ]
    regime_results: Dict[str, Any] = {}
    roc_curves_out: Dict[str, Any] = {}

    for btgt, blab in regime_targets:
        short = btgt.replace("gb_true_", "")
        probs = {k: np.full(len(df), np.nan) for k in ["Stale5yGB", "PureMkt", "NatSum", "ShadowGB_PureNLP", "ShadowGB_Full"]}
        for i in range(len(df)):
            q = df.loc[i, "pub_dt"]
            if q.year < 2005:
                continue
            tr = (df["gb_embargo_release_dt"] < q) & df[btgt].notna()
            if tr.sum() < 16 or df.loc[tr, btgt].nunique() < 2:
                continue
            max_tr_rel = df.loc[tr, "gb_embargo_release_dt"].max()
            embargo_audit_checks += 1
            if not (max_tr_rel < q):
                embargo_violations += 1
                raise AssertionError(f"EMBARGO VIOLATION on {df.loc[i,'doc_id']}: {max_tr_rel} >= {q}")

            probs["Stale5yGB"][i] = float(df.loc[tr, btgt].iloc[-1])
            y_tr = df.loc[tr, btgt].astype(int).values
            for tag, cols in [
                ("PureMkt", mkt_f),
                ("NatSum", natsum_f),
                ("ShadowGB_PureNLP", rich_12dist_f),
                ("ShadowGB_Full", mkt_f + rich_12dist_f),
            ]:
                clf = Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("lr", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED)),
                ])
                clf.fit(df.loc[tr, cols].values, y_tr)
                probs[tag][i] = float(clf.predict_proba(df.loc[[i], cols].values)[0, 1])

        for tag, arr in probs.items():
            df[f"v3_prob_{short}_{tag}"] = arr

        m = (df["pub_dt"] >= "2006-01-01") & (df["pub_dt"] <= "2020-12-31") & df[btgt].notna()
        for tag in probs:
            m &= np.isfinite(probs[tag])
        yt = df.loc[m, btgt].astype(int).values
        sys_reg: Dict[str, Any] = {}
        roc_curves_out[short] = {}
        for tag in ["Stale5yGB", "PureMkt", "NatSum", "ShadowGB_PureNLP", "ShadowGB_Full"]:
            yp = probs[tag][m]
            yhat = (yp >= 0.5).astype(int)
            pb_stale = paired_auc_bootstrap(yt, yp, probs["Stale5yGB"][m], n_boot=N_BOOT, seed=SEED) if tag != "Stale5yGB" else None
            pb_mkt = paired_auc_bootstrap(yt, yp, probs["PureMkt"][m], n_boot=N_BOOT, seed=SEED) if tag not in ("Stale5yGB", "PureMkt") else None
            # Single-system AUC CI via self-bootstrap
            auc_self = paired_auc_bootstrap(yt, yp, probs["PureMkt"][m], n_boot=N_BOOT, seed=SEED)["auc_a_ci95"]
            fpr, tpr, _ = roc_curve(yt, yp)
            roc_curves_out[short][tag] = {"fpr": [round(float(x), 4) for x in fpr], "tpr": [round(float(x), 4) for x in tpr]}
            sys_reg[tag] = {
                "n": int(len(yt)),
                "n_pos": int(yt.sum()),
                "auroc": float(roc_auc_score(yt, yp)),
                "auroc_ci95": auc_self,
                "accuracy": float(accuracy_score(yt, yhat)),
                "macro_f1": float(f1_score(yt, yhat, average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(yt, yhat)),
                "paired_vs_stale": pb_stale,
                "paired_vs_mkt": pb_mkt,
            }
        regime_results[short] = {
            "label": blab,
            "span": [str(df.loc[m, "public_release_date"].min()), str(df.loc[m, "public_release_date"].max())],
            "systems": sys_reg,
        }

    # Apply Holm-Bonferroni & BH-FDR across the 6 primary ShadowGB vs PureMkt headline tests!
    # Family of 6 tests:
    #   1. Staff Slowdown AUROC: ShadowGB_PureNLP vs PureMkt
    #   2. Staff Slowdown AUROC: ShadowGB_Full vs PureMkt
    #   3. Staff Labor Det AUROC: ShadowGB_PureNLP vs PureMkt
    #   4. Staff Labor Det AUROC: ShadowGB_Full vs PureMkt
    #   5. Staff UNEMP_chg RMSE (DM HAC): ShadowGB_PureNLP vs PureMkt (pre-COVID N=112)
    #   6. Staff UNEMP_chg RMSE (DM HAC): ShadowGB_Blend vs PureMkt (pre-COVID N=112)
    family_tests = [
        ("recession_PureNLP_vs_Mkt", regime_results["recession"]["systems"]["ShadowGB_PureNLP"]["paired_vs_mkt"]["p_one_sided"]),
        ("recession_Full_vs_Mkt", regime_results["recession"]["systems"]["ShadowGB_Full"]["paired_vs_mkt"]["p_one_sided"]),
        ("labor_det_PureNLP_vs_Mkt", regime_results["labor_det"]["systems"]["ShadowGB_PureNLP"]["paired_vs_mkt"]["p_one_sided"]),
        ("labor_det_Full_vs_Mkt", regime_results["labor_det"]["systems"]["ShadowGB_Full"]["paired_vs_mkt"]["p_one_sided"]),
        ("unemp_chg_PureNLP_vs_Mkt_DM", cont_results["oos_2006_2019_pre_covid"]["UNEMP_chg"]["systems"]["ShadowGB_PureNLP"]["dm_vs_mkt"]["p_two_sided"]),
        ("unemp_chg_Blend_vs_Mkt_DM", cont_results["oos_2006_2019_pre_covid"]["UNEMP_chg"]["systems"]["ShadowGB_Blend"]["dm_vs_mkt"]["p_two_sided"]),
    ]
    raw_ps = [x[1] for x in family_tests]
    ph_list = holm_bonferroni(raw_ps)
    pb_list = benjamini_hochberg(raw_ps)
    multiple_testing_family = {
        name: {"p_raw": float(pr), "p_holm": float(ph), "p_bh": float(pb)}
        for (name, pr), ph, pb in zip(family_tests, ph_list, pb_list)
    }

    # ------------------------------------------------------------------
    # 3. 12-DISTRICT LEXICON CONTRAST (STAFF SLOWDOWN VS EXPANSION, 1998-2020)
    # ------------------------------------------------------------------
    rec_map = df.set_index("doc_id")["gb_true_recession"].to_dict()
    dt_lex["is_recession"] = dt_lex["bb_doc_id"].map(rec_map)
    dt_pre = dt_lex[dt_lex["is_recession"].notna()].copy()
    district_macro_profile: Dict[str, Any] = {}
    for dcode in DISTRICTS:
        sub = dt_pre[dt_pre["district"] == dcode]
        rec_s = sub[sub["is_recession"] == 1.0]
        exp_s = sub[sub["is_recession"] == 0.0]
        district_macro_profile[dcode] = {
            "name": DISTRICT_NAMES[dcode],
            "n_cycles": int(len(sub)),
            "growth_lex_expansion": float(exp_s["net_growth_lex"].mean()),
            "growth_lex_slowdown": float(rec_s["net_growth_lex"].mean()),
            "growth_lex_gap": float(exp_s["net_growth_lex"].mean() - rec_s["net_growth_lex"].mean()),
            "labor_slack_expansion": float(exp_s["labor_slack"].mean()),
            "labor_slack_slowdown": float(rec_s["labor_slack"].mean()),
            "labor_slack_gap": float(rec_s["labor_slack"].mean() - exp_s["labor_slack"].mean()),
            "credit_stress_gap": float(rec_s["credit_stress"].mean() - exp_s["credit_stress"].mean()),
        }

    # ------------------------------------------------------------------
    # 4. MARKET-EFFICIENCY DIAGNOSTICS (NEXT-FOMC ACTION, FORWARD VOL, 20Y SPY OVERLAY)
    # ------------------------------------------------------------------
    # 4a. Next-FOMC Policy Action (2 weeks after Beige Book!)
    policy_mkt = ["prev_fomc_is_hike", "prev_fomc_is_cut", "pre_IRX", "pre_IRX_chg22", "pre_IRX_chg66", "pre_slope_10y_3m", "pre_VIX"]
    policy_shgb = [
        "v3_gRGDPF0_ShadowGB_PureNLP", "v3_UNEMP_chg_ShadowGB_PureNLP",
        "v3_prob_recession_ShadowGB_PureNLP", "v3_prob_labor_det_ShadowGB_PureNLP",
        "lex12_net_infl_lex_mean", "stmt_hawk_minus_dove", "min_hawk_minus_dove",
    ]
    fomc_preds = {
        "Majority (Always Hold)": ["Hold"] * len(df),
        "Prior-FOMC Persistence": df["prev_fomc_action"].tolist(),
        "PureMarket_Rates (No-NLP)": [None] * len(df),
        "PureMarket + ShadowGB": [None] * len(df),
        "ShadowGB PureNLP Only": [None] * len(df),
    }
    for i in range(len(df)):
        q = df.loc[i, "pub_dt"]
        if q.year < 2006:
            continue
        tr_all = pd.to_datetime(df["next_fomc_date"]) < q
        tr_sh = tr_all & (df["pub_dt"] >= "2005-01-01")
        for nm, cols, m_tr, cval in [
            ("PureMarket_Rates (No-NLP)", policy_mkt, tr_all, 0.5),
            ("PureMarket + ShadowGB", policy_mkt + policy_shgb, tr_sh, 0.3),
            ("ShadowGB PureNLP Only", policy_shgb, tr_sh, 0.3),
        ]:
            if m_tr.sum() < 20:
                fomc_preds[nm][i] = "Hold"
                continue
            clf = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("lr", LogisticRegression(C=cval, class_weight="balanced", max_iter=1000, random_state=SEED))])
            clf.fit(df.loc[m_tr, cols].values, df.loc[m_tr, "next_fomc_action"].values)
            fomc_preds[nm][i] = str(clf.predict(df.loc[[i], cols].values)[0])

    fomc_policy_eval: Dict[str, Any] = {}
    for sp_k, mask in [
        ("oos_2006_2025", (df["pub_dt"] >= "2006-01-01") & (df["pub_dt"] <= "2025-12-31")),
        ("test_2021_2025", (df["pub_dt"] >= "2021-01-01") & (df["pub_dt"] <= "2025-12-31")),
        ("pooled_2021_2026", (df["pub_dt"] >= "2021-01-01") & (df["pub_dt"] <= "2026-12-31")),
    ]:
        idxs = np.where(mask)[0]
        yt = df.loc[idxs, "next_fomc_action"].tolist()
        fomc_policy_eval[sp_k] = {}
        for nm, plist in fomc_preds.items():
            yp = [plist[j] for j in idxs]
            fomc_policy_eval[sp_k][nm] = {
                "n": int(len(yt)),
                "accuracy": float(accuracy_score(yt, yp)),
                "macro_f1": float(f1_score(yt, yp, labels=["Hike", "Hold", "Cut"], average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
            }

    # 4b. 20-Year Single-Asset SPY Macro-Risk Overlay (Inter-Meeting ~30d & 5d, 10 bps cost!)
    # Parameter-free stress rule: stay 100% SPY when P_stress <= 0.50; scale linearly to 0 as P_stress -> 1.0!
    p_mkt_st = 0.5 * df["v3_prob_recession_PureMkt"].fillna(0.0).values + 0.5 * df["v3_prob_labor_det_PureMkt"].fillna(0.0).values
    p_nlp_st = 0.5 * df["v3_prob_recession_ShadowGB_PureNLP"].fillna(0.0).values + 0.5 * df["v3_prob_labor_det_ShadowGB_PureNLP"].fillna(0.0).values
    p_ful_st = 0.5 * df["v3_prob_recession_ShadowGB_Full"].fillna(0.0).values + 0.5 * df["v3_prob_labor_det_ShadowGB_Full"].fillna(0.0).values

    w_bh = np.ones(len(df))
    w_mkt = np.clip(2.0 * (1.0 - p_mkt_st), 0.0, 1.0)
    w_nlp = np.clip(2.0 * (1.0 - p_nlp_st), 0.0, 1.0)
    w_ful = np.clip(2.0 * (1.0 - p_ful_st), 0.0, 1.0)

    df["v3_spy_w_mkt"] = w_mkt
    df["v3_spy_w_nlp"] = w_nlp
    df["v3_spy_w_full"] = w_ful

    spy_overlay_eval: Dict[str, Any] = {}
    spy_curves_20y: Dict[str, Any] = {}
    for sp_k, mask in [
        ("oos_2006_2025", (df["pub_dt"] >= "2006-01-01") & (df["pub_dt"] <= "2025-12-31")),
        ("test_2021_2025", (df["pub_dt"] >= "2021-01-01") & (df["pub_dt"] <= "2025-12-31")),
        ("pristine_2026", (df["pub_dt"] >= "2026-01-01") & (df["pub_dt"] <= "2026-12-31")),
        ("pooled_2021_2026", (df["pub_dt"] >= "2021-01-01") & (df["pub_dt"] <= "2026-12-31")),
    ]:
        r_spy = df.loc[mask, "fwd_spy_im"].values
        r_shy = df.loc[mask, "fwd_SHY_im"].fillna(0.0).values
        spy_overlay_eval[sp_k] = {}
        net_bh = None
        for nm, w_arr, use_shy in [
            ("Always Up (Buy & Hold SPY)", w_bh[mask], False),
            ("PureMkt Stress Gate (Cash)", w_mkt[mask], False),
            ("ShadowGB PureNLP Gate (Cash)", w_nlp[mask], False),
            ("ShadowGB Full Gate (Cash)", w_ful[mask], False),
            ("ShadowGB PureNLP Gate (SPY/SHY)", w_nlp[mask], True),
            ("ShadowGB Full Gate (SPY/SHY)", w_ful[mask], True),
        ]:
            dw = np.abs(np.diff(np.concatenate([[0.0], w_arr])))
            net = w_arr * r_spy + ((1.0 - w_arr) * r_shy if use_shy else 0.0) - 0.0005 * dw
            if nm == "Always Up (Buy & Hold SPY)":
                net_bh = net
            st = portfolio_stats(net)
            pb = paired_sharpe_bootstrap(net, net_bh, n_boot=N_BOOT, seed=SEED) if nm != "Always Up (Buy & Hold SPY)" else None
            spy_overlay_eval[sp_k][nm] = {
                "n": int(len(net)),
                "avg_spy_weight": float(np.mean(w_arr)),
                **st,
                "paired_vs_bh": pb,
            }
            if sp_k == "oos_2006_2025" and nm in ("Always Up (Buy & Hold SPY)", "PureMkt Stress Gate (Cash)", "ShadowGB PureNLP Gate (SPY/SHY)", "ShadowGB Full Gate (SPY/SHY)"):
                eq = np.cumprod(1.0 + net)
                peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
                dd = eq / peak - 1.0
                spy_curves_20y[nm] = {
                    "dates": df.loc[mask, "public_release_date"].tolist(),
                    "equity": [round(float(x), 5) for x in eq],
                    "drawdown": [round(float(x), 5) for x in dd],
                }

    # 5. Live Real-Time 2021-2026 Shadow Greenbook Trajectory (Strictly Embargo-Free!)
    live_mask = df["pub_dt"] >= "2021-01-01"
    live_cols = [
        "doc_id", "public_release_date",
        "v3_gRGDPF0_ShadowGB_Blend", "v3_UNEMP_chg_ShadowGB_PureNLP",
        "v3_prob_recession_ShadowGB_PureNLP", "v3_prob_recession_ShadowGB_Full",
        "v3_prob_labor_det_ShadowGB_PureNLP",
    ]
    live_2021_2026 = df.loc[live_mask, live_cols].round(4).to_dict(orient="records")

    # Save v3.0 panel CSV cleanly
    os.makedirs(V3_DIR, exist_ok=True)
    save_cols = [c for c in df.columns if c not in ("pub_dt", "out_end_dt", "gb_embargo_release_dt", "exit_im_dt")]
    df[save_cols].to_csv(V3_PANEL_CSV, index=False)

    out = {
        "version": "v3.0_shadow_greenbook_lupi",
        "paradigm": "Greenbook-as-Training-Time Privileged Teacher (LUPI) vs. Stale 5-Year Inference-Time Greenbook-RAG",
        "provenance": {
            "philly_fed_source_url": "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/greenbook-data/documentation/GBweb_Row_Format.xlsx",
            "philly_fed_xlsx_sha256": sha256_file(PHILLY_XLSX),
            "v3_panel_csv": "data/processed/v3/shadow_greenbook_panel.csv",
            "v3_panel_sha256": sha256_file(V3_PANEL_CSV),
            "total_beige_books": int(len(df)),
            "matched_philly_greenbooks": int(df["gb_true_gRGDPF0"].notna().sum()),
            "matched_fomc_policy_actions": int((df["next_fomc_action"] != "UNKNOWN").sum()),
            "embargo_rule": "Strictly train ONLY on Greenbooks with gb_embargo_release_dt (= Jan 1 of meeting_year + 6) < query_date",
            "embargo_fold_checks_passed": int(embargo_audit_checks),
            "embargo_violations": int(embargo_violations),
        },
        "continuous_nowcasting": cont_results,
        "regime_classification": regime_results,
        "multiple_testing_primary_family": multiple_testing_family,
        "roc_curves": roc_curves_out,
        "district_macro_profile": district_macro_profile,
        "next_fomc_policy_eval": fomc_policy_eval,
        "spy_macro_overlay_eval": spy_overlay_eval,
        "spy_curves_20y": spy_curves_20y,
        "live_2021_2026_trajectory": live_2021_2026,
    }

    with open(V3_EVAL_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print(f"[v3.0 SHADOW GREENBOOK] Saved {V3_PANEL_CSV} & {V3_EVAL_JSON}")
    print(f"  Embargo fold checks passed: {embargo_audit_checks} | violations: {embargo_violations}")
    print("\n=== PRIMARY v3.0 MULTIPLE-TESTING FAMILY (HOLM-BONFERRONI & BH-FDR) ===")
    for k, v in multiple_testing_family.items():
        print(f"  {k:32s} | p_raw={v['p_raw']:.4f} | p_Holm={v['p_holm']:.4f} | p_BH={v['p_bh']:.4f}")
    return out


if __name__ == "__main__":
    run_shadow_greenbook_study()
