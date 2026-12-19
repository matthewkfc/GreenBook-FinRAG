"""
src/evaluate.py
Evaluation & trading simulation for GreenBook-FinRAG (Huahui Wu).

TA rules enforced:
- Rule 6: rationales are scored by evaluate_rationales(), separately from direction accuracy,
  with explicit separation of (1) citation existence / retrieval traceability, (2) date /
  leakage compliance, and (3) semantic faithfulness (human single-rater scores + automated
  heuristic, clearly distinguished).
- Rule 7: positions Up -> +1 (Long), Down -> -1 (Short), Flat -> 0 (cash). Entry at the T+1
  Open (first trading open strictly after public_release_date) through T+6 Open is built into
  forward_5d_return. Each active 5-day position pays 10 bps (0.0010) total round-trip cost
  (equivalent to 5 bps per leg on entry and exit; Flat pays 0 bps).

Metrics: Accuracy, Macro-F1 over (Up, Down, Flat), Balanced Accuracy, per-class Precision /
Recall / F1, 3x3 Confusion Matrix, annualized Sharpe net of costs, and percentile bootstrap
95% CIs. paired_bootstrap() compares two systems on the same resampled events, returning
paired difference 95% CIs (plus exploratory 90% CIs) and one-sided bootstrap exceedance
proportions, adjusted across the baseline family via Holm-Bonferroni and Benjamini-Hochberg.

Sharpe annualization: each Beige Book is one non-overlapping 5-day trade and there are
about 8 releases a year, with the strategy in cash between releases. Annual Sharpe is
therefore per-trade Sharpe * sqrt(8), not sqrt(252/5). The risk-free rate is taken as 0.
Beige Book windows are about six weeks apart and do not overlap, so an i.i.d. event
bootstrap is appropriate here.

Usage:
  python -m src.evaluate                      # all baselines on data/processed_dataset.csv
  python -m src.evaluate --with-llm           # also run FinRAG + No-RAG via Ollama, saved to
                                              # data/llm_predictions.csv (resumable)
  python -m src.evaluate --predictions results/llm_predictions.csv --out results/evaluation_metrics.json
                                              # score a saved LLM run (no Ollama needed)
"""

import argparse
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.baselines import LABELS, label_from_return

POSITION = {"Up": 1, "Down": -1, "Flat": 0}
# 10 bps (0.0010) total round-trip cost per active 5-day trade (5 bps entry + 5 bps exit).
TRANSACTION_COST = 0.0010
EVENTS_PER_YEAR = 8
N_BOOT = 10_000
SEED = 42
METRICS = ("accuracy", "macro_f1", "sharpe_net")

DOC_ID_RE = re.compile(r"\b(?:GB|BB)_\d{4}_\d{2}_\d{2}\b")
DOC_ID_TAG_RE = re.compile(r"doc_id[:\s]+([A-Za-z0-9_\-]+)", flags=re.IGNORECASE)
ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
PCT_RE = re.compile(r"[+-]?\d+(?:\.\d+)?%")
TASK_THRESHOLD_PCTS = {"+1.0%", "-1.0%", "1.0%", "+1%", "-1%", "1%"}

# Queries strictly before this date are the development window. The first test Beige Book
# is 2024-01-17, and the last development outcome window closes on 2023-12-07, a 41-day gap.
HOLDOUT_DEV_BEFORE = "2024-01-01"


# ---------------------------------------------------------------------------
# Input checks and building blocks
# ---------------------------------------------------------------------------

def _encode(labels: Sequence[str], name: str) -> np.ndarray:
    labels = [str(x) for x in labels]
    unknown = sorted(set(labels) - set(LABELS))
    if unknown:
        raise ValueError(f"{name} contains labels outside {LABELS}: {unknown}")
    return np.array([LABELS.index(x) for x in labels], dtype=np.int64)


def _prepare(
    y_true,
    y_pred,
    returns,
    up_threshold: Optional[float] = None,
    down_threshold: Optional[float] = None,
    check_return_alignment: bool = True,
):
    if not (len(y_true) == len(y_pred) == len(returns)):
        raise ValueError(
            f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}, returns={len(returns)}"
        )
    if len(y_true) == 0:
        raise ValueError("Nothing to evaluate: inputs are empty.")
    r = np.asarray(returns, dtype=float)
    if check_return_alignment:
        if up_threshold is None or down_threshold is None:
            implied = [label_from_return(x) for x in r]
        else:
            implied = [label_from_return(x, up_threshold, down_threshold) for x in r]
        mismatched = [i for i, (a, b) in enumerate(zip(y_true, implied)) if str(a) != b]
        if mismatched:
            raise ValueError(
                f"{len(mismatched)} y_true labels disagree with their returns (first index "
                f"{mismatched[0]}); y_true, y_pred and returns are probably misaligned."
            )
    return _encode(y_true, "y_true"), _encode(y_pred, "y_pred"), r


def strategy_returns(
    y_pred: Sequence[str],
    returns: Sequence[float],
    cost: float = TRANSACTION_COST,
) -> np.ndarray:
    """Per-event net return: position * forward_5d_return - cost * |position|.

    cost (default 0.0010 = 10 bps) is deducted once per active 5-day round-trip position
    (Up = +1, Down = -1; Flat = 0 pays 0 cost).
    """
    pos = np.array([POSITION[str(p)] for p in y_pred], dtype=float)
    return pos * np.asarray(returns, dtype=float) - cost * np.abs(pos)


def _positions(pred_codes: np.ndarray) -> np.ndarray:
    return np.array([POSITION[lbl] for lbl in LABELS], dtype=float)[pred_codes]


def _accuracy(yt: np.ndarray, yp: np.ndarray) -> np.ndarray:
    return (yt == yp).mean(axis=-1)


def _macro_f1(yt: np.ndarray, yp: np.ndarray) -> np.ndarray:
    """Macro-F1 over all three labels; a class absent from both y_true and y_pred scores 0
    (same as sklearn with zero_division=0). Works on 1-D arrays or (B, n) resamples."""
    scores = []
    for c in range(len(LABELS)):
        tp = ((yt == c) & (yp == c)).sum(axis=-1)
        fp = ((yt != c) & (yp == c)).sum(axis=-1)
        fn = ((yt == c) & (yp != c)).sum(axis=-1)
        denom = 2 * tp + fp + fn
        scores.append(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0))
    return np.mean(scores, axis=0)


def _per_class_metrics(yt: np.ndarray, yp: np.ndarray) -> Dict[str, Dict[str, Any]]:
    """Per-class precision, recall, F1, and support in LABELS order (zero_division=0)."""
    out: Dict[str, Dict[str, Any]] = {}
    for c, lbl in enumerate(LABELS):
        tp = int(((yt == c) & (yp == c)).sum())
        fp = int(((yt != c) & (yp == c)).sum())
        fn = int(((yt == c) & (yp != c)).sum())
        support = int((yt == c).sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        out[lbl] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support,
        }
    return out


def _balanced_accuracy(yt: np.ndarray, yp: np.ndarray) -> float:
    """Mean recall over classes present in y_true (matches sklearn balanced_accuracy_score)."""
    recalls = []
    for c in range(len(LABELS)):
        support = int((yt == c).sum())
        if support > 0:
            tp = int(((yt == c) & (yp == c)).sum())
            recalls.append(tp / support)
    return float(np.mean(recalls)) if recalls else float("nan")


def _confusion_matrix(yt: np.ndarray, yp: np.ndarray) -> Dict[str, Any]:
    """3x3 confusion matrix in LABELS order (rows = gold truth, cols = predicted)."""
    mat = []
    for r in range(len(LABELS)):
        row = []
        for c in range(len(LABELS)):
            row.append(int(((yt == r) & (yp == c)).sum()))
        mat.append(row)
    return {"labels": list(LABELS), "matrix": mat}


def _sharpe(net: np.ndarray, periods_per_year: float) -> np.ndarray:
    """Annualized Sharpe (risk-free rate = 0); NaN when there is no variation (e.g. always Flat)."""
    mean = net.mean(axis=-1)
    std = net.std(axis=-1, ddof=1) if net.shape[-1] > 1 else np.zeros_like(mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(std > 1e-12, mean / std * np.sqrt(periods_per_year), np.nan)


def _metric_arrays(yt, yp, r, cost, periods_per_year) -> Dict[str, np.ndarray]:
    net = _positions(yp) * r - cost * np.abs(_positions(yp))
    return {
        "accuracy": _accuracy(yt, yp),
        "macro_f1": _macro_f1(yt, yp),
        "sharpe_net": _sharpe(net, periods_per_year),
    }


def _ci(samples: np.ndarray, alpha: float) -> List[float]:
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(finite, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [float(lo), float(hi)]


# ---------------------------------------------------------------------------
# Multiple-comparison corrections
# ---------------------------------------------------------------------------

def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down family-wise error rate adjustment (ignores NaN entries)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    valid_idx = np.where(np.isfinite(p))[0]
    m = len(valid_idx)
    if m == 0:
        return out.tolist()
    order = valid_idx[np.argsort(p[valid_idx])]
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * float(p[idx]))
        running_max = max(running_max, adj)
        out[idx] = running_max
    return [float(x) for x in out]


def benjamini_hochberg(pvals: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg false discovery rate adjustment (ignores NaN entries)."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    valid_idx = np.where(np.isfinite(p))[0]
    m = len(valid_idx)
    if m == 0:
        return out.tolist()
    order = valid_idx[np.argsort(p[valid_idx])]
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        adj = min(1.0, (m / (rank + 1)) * float(p[idx]))
        running_min = min(running_min, adj)
        out[idx] = running_min
    return [float(x) for x in out]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def bootstrap_ci(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    returns: Sequence[float],
    n_boot: int = N_BOOT,
    seed: int = SEED,
    alpha: float = 0.05,
    cost: float = TRANSACTION_COST,
    periods_per_year: float = EVENTS_PER_YEAR,
) -> Dict[str, list]:
    """Percentile bootstrap CIs for Accuracy, Macro-F1 and net Sharpe (resampling events)."""
    yt, yp, r = _prepare(y_true, y_pred, returns)
    idx = np.random.default_rng(seed).integers(0, len(yt), size=(n_boot, len(yt)))
    boot = _metric_arrays(yt[idx], yp[idx], r[idx], cost, periods_per_year)
    return {m: _ci(boot[m], alpha) for m in METRICS}


def evaluate_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    returns: Sequence[float],
    cost: float = TRANSACTION_COST,
    periods_per_year: float = EVENTS_PER_YEAR,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> Dict[str, Any]:
    """
    Directional metrics (Accuracy, Macro-F1, Balanced Accuracy, per-class Precision/Recall/F1,
    3x3 Confusion Matrix), trading metrics (net Sharpe at 10 bps round-trip per active position,
    plus gross Sharpe and cumulative return for context), and percentile bootstrap 95% CIs.

    returns must be forward_5d_return (T+1 Open to T+6 Open) for the same events, in the
    same order as y_true / y_pred.
    """
    yt, yp, r = _prepare(y_true, y_pred, returns)
    point = _metric_arrays(yt, yp, r, cost, periods_per_year)
    gross = _sharpe(_positions(yp) * r, periods_per_year)
    net = _positions(yp) * r - cost * np.abs(_positions(yp))
    cis = bootstrap_ci(y_true, y_pred, returns, n_boot, seed, 0.05, cost, periods_per_year)

    result: Dict[str, Any] = {"n": int(len(yt))}
    for m in METRICS:
        result[m] = float(point[m])
        result[f"{m}_ci95"] = cis[m]
    result.update(
        {
            "balanced_accuracy": _balanced_accuracy(yt, yp),
            "per_class": _per_class_metrics(yt, yp),
            "confusion_matrix": _confusion_matrix(yt, yp),
            "sharpe_gross": float(gross),
            "n_trades": int(np.count_nonzero(_positions(yp))),
            "cum_net_return": float(np.prod(1.0 + net) - 1.0),
            "pred_distribution": {lbl: int((yp == i).sum()) for i, lbl in enumerate(LABELS)},
            "gold_distribution": {lbl: int((yt == i).sum()) for i, lbl in enumerate(LABELS)},
        }
    )
    return result


def paired_bootstrap(
    y_true: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    returns: Sequence[float],
    n_boot: int = N_BOOT,
    seed: int = SEED,
    cost: float = TRANSACTION_COST,
    periods_per_year: float = EVENTS_PER_YEAR,
) -> Dict[str, Dict[str, Any]]:
    """
    Paired bootstrap for system A minus system B: both are scored on the same resampled
    events so shared market regime difficulty cancels out.

    For each metric in METRICS returns:
      - diff: observed (A - B) point difference
      - diff_ci95: 95% percentile bootstrap interval [2.5%, 97.5%] of (boot_A - boot_B)
      - diff_ci90: 90% percentile bootstrap interval [5%, 95%] (for exploratory TOST inspection)
      - p_value: empirical one-sided bootstrap non-superiority proportion
        mean(boot_A - boot_B <= 0), i.e., share of resamples in which A is not strictly
        better than B (testing the directional hypothesis H1: A > B). This is a non-parametric
        one-sided bootstrap proportion, not a standard two-sided asymptotic p-value.
      - n_discordant: count of events where pred_a != pred_b.
    """
    yt, ya, r = _prepare(y_true, pred_a, returns)
    _, yb, _ = _prepare(y_true, pred_b, returns)
    point_a = _metric_arrays(yt, ya, r, cost, periods_per_year)
    point_b = _metric_arrays(yt, yb, r, cost, periods_per_year)

    idx = np.random.default_rng(seed).integers(0, len(yt), size=(n_boot, len(yt)))
    boot_a = _metric_arrays(yt[idx], ya[idx], r[idx], cost, periods_per_year)
    boot_b = _metric_arrays(yt[idx], yb[idx], r[idx], cost, periods_per_year)
    n_discordant = int((ya != yb).sum())

    out: Dict[str, Dict[str, Any]] = {}
    for m in METRICS:
        diff = boot_a[m] - boot_b[m]
        finite = diff[np.isfinite(diff)]
        out[m] = {
            "diff": float(point_a[m] - point_b[m]),
            "diff_ci95": _ci(diff, 0.05),
            "diff_ci90": _ci(diff, 0.10),
            "p_value": float((finite <= 0).mean()) if finite.size else float("nan"),
            "n_discordant": n_discordant,
        }
    return out


# ---------------------------------------------------------------------------
# Rationale checks (TA Rule 6): separated into 3 explicit layers
# ---------------------------------------------------------------------------

def _normalize_fractions(text: str) -> str:
    """Expand common Unicode fractions from Fed Tealbook PDFs for numeric grounding checks."""
    out = text
    out = re.sub(r"(\d)\s*¼", r"\1.25", out)
    out = re.sub(r"(\d)\s*½", r"\1.5", out)
    out = re.sub(r"(\d)\s*¾", r"\1.75", out)
    out = out.replace("¼", "0.25").replace("½", "0.5").replace("¾", "0.75")
    return out


def evaluate_rationales(
    rationales: Sequence[str],
    retrieved_docs_list: Sequence[Any],
    query_dates: Optional[Sequence[str]] = None,
    beige_book_texts: Optional[Sequence[str]] = None,
    embedder: Any = None,
) -> Dict[str, Any]:
    """
    TA Rule 6: rationale evaluation separated from directional accuracy into three
    explicit layers:
      1. Citation existence / retrieval traceability:
         - cites_retrieved_doc_rate: cites >=1 actually retrieved doc_id (structurally 0%
           when no documents are retrieved, e.g., No-RAG).
         - hallucinated_doc_id_rate: cites a standard GB_/BB_ doc_id not in retrieved set.
         - fabricated_doc_id_tag_rate: writes any free-form `doc_id: <token>` where `<token>`
           is not in the retrieved set (catches No-RAG non-standard invented IDs).
         - mentions_greenbook_without_context_rate: references "Greenbook" despite having
           zero retrieved documents.
      2. Date / leakage compliance:
         - unsupported_date_rate: ISO YYYY-MM-DD dates not in query_date or retrieved metadata.
         - future_date_rate: ISO YYYY-MM-DD dates strictly after query_date.
      3. Automated semantic-support heuristic (explicitly heuristic, NOT ground-truth
         semantic faithfulness):
         - ungrounded_pct_rate: non-threshold percentage values absent from both the Beige
           Book text and retrieved Greenbook excerpts (after Unicode fraction expansion).
         - mean_max_cosine_to_retrieved_gb / mean_cosine_to_beigebook (when embedder provided).
    """
    if len(rationales) != len(retrieved_docs_list):
        raise ValueError("rationales and retrieved_docs_list must have the same length.")
    if query_dates is not None and len(query_dates) != len(rationales):
        raise ValueError("query_dates must have the same length as rationales.")
    if beige_book_texts is not None and len(beige_book_texts) != len(rationales):
        raise ValueError("beige_book_texts must have the same length as rationales.")

    items = []
    gb_cos_scores: List[float] = []
    bb_cos_scores: List[float] = []

    for i, (text, docs) in enumerate(zip(rationales, retrieved_docs_list)):
        text = "" if text is None else str(text)
        ret_texts: List[str] = []
        if isinstance(docs, pd.DataFrame):
            retrieved_ids = set(docs["doc_id"].astype(str)) if "doc_id" in docs else set()
            date_cols = [
                c
                for c in (
                    "meeting_date",
                    "public_release_date",
                    "outcome_start",
                    "outcome_end",
                    "outcome_end_date",
                    "contemp_outcome_start",
                    "contemp_outcome_end",
                    "contemp_outcome_end_date",
                )
                if c in docs
            ]
            known_dates = set(docs[date_cols].astype(str).to_numpy().ravel()) if date_cols else set()
            if "text" in docs:
                ret_texts = [str(t) for t in docs["text"].dropna().tolist()]
        else:
            retrieved_ids, known_dates = {str(d) for d in (docs or [])}, set()

        q_date = str(query_dates[i]) if query_dates is not None else None
        if q_date:
            known_dates.add(q_date)

        cited = set(DOC_ID_RE.findall(text))
        tag_tokens = DOC_ID_TAG_RE.findall(text)
        fabricated_tags = sorted(t for t in set(tag_tokens) if t not in retrieved_ids)
        dates = set(ISO_DATE_RE.findall(text))
        future = sorted(d for d in dates if q_date and d > q_date)
        mentions_gb_no_ctx = bool((not retrieved_ids) and re.search(r"greenbook", text, flags=re.IGNORECASE))

        # Automated heuristic: check non-threshold percentage claims against source texts & supplied metadata returns
        pcts = [p for p in PCT_RE.findall(text) if p not in TASK_THRESHOLD_PCTS]
        bb_txt = str(beige_book_texts[i]) if beige_book_texts is not None else ""
        meta_pcts: List[str] = []
        if isinstance(docs, pd.DataFrame) and not docs.empty:
            for rcol in ("contemp_5d_return", "forward_5d_return", "forward_return", "hist_return_open_to_open"):
                if rcol in docs.columns:
                    for val in pd.to_numeric(docs[rcol], errors="coerce").dropna().tolist():
                        meta_pcts.append(f"{val * 100:.2f}")
                        meta_pcts.append(f"{abs(val * 100):.2f}")
                        meta_pcts.append(f"{val * 100:.1f}")
                        meta_pcts.append(f"{abs(val * 100):.1f}")
        source_blob = _normalize_fractions(bb_txt + " " + " ".join(ret_texts) + " " + " ".join(meta_pcts))
        ungrounded_pcts = sorted(
            p for p in set(pcts) if p.lstrip("+-").rstrip("%") not in source_blob
        ) if (pcts and (bb_txt or ret_texts or not retrieved_ids)) else []

        gb_cos: Optional[float] = None
        bb_cos: Optional[float] = None
        if embedder is not None and text.strip():
            v_rat = embedder.encode([text], normalize_embeddings=True, show_progress_bar=False)
            if ret_texts:
                v_ret = embedder.encode(ret_texts, normalize_embeddings=True, show_progress_bar=False)
                gb_cos = float((v_rat @ v_ret.T).max())
            else:
                gb_cos = 0.0
            gb_cos_scores.append(gb_cos)
            if bb_txt:
                v_bb = embedder.encode([bb_txt], normalize_embeddings=True, show_progress_bar=False)
                bb_cos = float((v_rat @ v_bb.T)[0, 0])
                bb_cos_scores.append(bb_cos)

        items.append(
            {
                "index": i,
                "empty": not text.strip(),
                "has_retrieved_context": bool(retrieved_ids),
                "cited_ids": sorted(cited),
                "cites_retrieved": bool(cited & retrieved_ids),
                "hallucinated_ids": sorted(cited - retrieved_ids),
                "fabricated_doc_id_tags": fabricated_tags,
                "mentions_greenbook_without_context": mentions_gb_no_ctx,
                "unsupported_dates": sorted(dates - known_dates),
                "future_dates": future,
                "ungrounded_pcts": ungrounded_pcts,
                "max_cosine_to_retrieved_gb": gb_cos,
                "cosine_to_beigebook": bb_cos,
            }
        )

    n = len(items)

    def rate(key: str) -> Optional[float]:
        return float(np.mean([bool(it[key]) for it in items])) if n else None

    has_any_context = any(it["has_retrieved_context"] for it in items)
    return {
        "n": n,
        "has_retrieved_context": has_any_context,
        "empty_rate": rate("empty"),
        # Layer 1: Citation existence / retrieval traceability
        "cites_retrieved_doc_rate": rate("cites_retrieved"),
        "hallucinated_doc_id_rate": rate("hallucinated_ids"),
        "fabricated_doc_id_tag_rate": rate("fabricated_doc_id_tags"),
        "mentions_greenbook_without_context_rate": rate("mentions_greenbook_without_context"),
        # Layer 2: Date / leakage compliance
        "unsupported_date_rate": rate("unsupported_dates"),
        "future_date_rate": rate("future_dates") if query_dates is not None else None,
        # Layer 3 (Automated heuristic, NOT ground-truth faithfulness)
        "semantic_heuristic": {
            "is_heuristic": True,
            "ungrounded_pct_rate": rate("ungrounded_pcts"),
            "mean_max_cosine_to_retrieved_gb": float(np.mean(gb_cos_scores)) if gb_cos_scores else None,
            "min_max_cosine_to_retrieved_gb": float(np.min(gb_cos_scores)) if gb_cos_scores else None,
            "max_max_cosine_to_retrieved_gb": float(np.max(gb_cos_scores)) if gb_cos_scores else None,
            "mean_cosine_to_beigebook": float(np.mean(bb_cos_scores)) if bb_cos_scores else None,
        },
        "per_item": items,
    }


# ---------------------------------------------------------------------------
# Loading saved LLM runs
# ---------------------------------------------------------------------------

def load_llm_predictions(
    path: str,
    doc_ids: Sequence[str],
    release_dates: Optional[Dict[str, str]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Reads a CSV written by baselines.run_llm_system and returns {system: rows}, with each
    system's rows aligned to doc_ids. A system that does not cover every Beige Book
    raises, so a half-finished run is never scored as if it were complete.

    release_dates ({doc_id: public_release_date}) replaces the CSV's query_date column.
    Opening and re-saving the CSV in Excel rewrites ISO dates in the locale format
    (2022-01-12 -> 12/1/2022), which breaks the date checks in evaluate_rationales, so
    the dataset's dates are the ones to trust.
    """
    preds = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing_cols = {"doc_id", "system", "prediction", "query_date"} - set(preds.columns)
    if missing_cols:
        raise ValueError(f"{path} is missing columns {sorted(missing_cols)}")
    if release_dates is not None:
        canonical = preds["doc_id"].map(release_dates)
        changed = canonical.notna() & (canonical != preds["query_date"])
        if changed.any():
            example = preds.loc[changed, "query_date"].iloc[0]
            print(
                f"[NOTE] {int(changed.sum())} query_date values in {path} are not the dataset's ISO "
                f"release dates (e.g. {example!r}, typical after an Excel re-save); "
                "using public_release_date from the dataset instead."
            )
        preds["query_date"] = canonical.fillna(preds["query_date"])
    out = {}
    for system, rows in preds.groupby("system", sort=False):
        rows = rows.drop_duplicates("doc_id", keep="last").set_index("doc_id")
        missing = [d for d in doc_ids if d not in rows.index]
        if missing:
            raise ValueError(
                f"{system} in {path} covers {len(doc_ids) - len(missing)}/{len(doc_ids)} Beige Books "
                f"(first missing: {missing[0]}); finish the run before scoring it."
            )
        out[system] = rows.loc[list(doc_ids)].reset_index()
    return out


def rationale_report(
    rows: pd.DataFrame,
    df: pd.DataFrame,
    embedder: Any = None,
) -> Dict[str, Any]:
    """evaluate_rationales() for one saved LLM system, looking up retrieved doc metadata & texts in df."""
    meta = df.drop_duplicates("doc_id").set_index("doc_id")
    docs_list = []
    bb_texts = []
    for _, row in rows.iterrows():
        ids = row.get("retrieved_ids", "")
        id_list = [d for d in str(ids).split(";") if d]
        docs_list.append(meta.reindex(id_list).rename_axis("doc_id").reset_index())
        doc_id = str(row["doc_id"])
        bb_texts.append(str(meta.loc[doc_id, "text"]) if doc_id in meta.index else "")

    report = evaluate_rationales(
        rows["rationale"].tolist(),
        docs_list,
        rows["query_date"].tolist(),
        beige_book_texts=bb_texts,
        embedder=embedder,
    )

    raw_scores = pd.to_numeric(rows.get("human_score", pd.Series(dtype=str)), errors="coerce")
    valid_scores = raw_scores.dropna()
    score2_with_unsup_date = 0
    for idx_i, score_val in enumerate(raw_scores.tolist()):
        if pd.notna(score_val) and int(score_val) == 2:
            if report["per_item"][idx_i]["unsupported_dates"]:
                score2_with_unsup_date += 1

    report["human_scores"] = (
        {
            "n_rated": int(len(valid_scores)),
            "mean": float(valid_scores.mean()),
            "distribution": {
                str(int(s)): int((valid_scores == s).sum()) for s in sorted(valid_scores.unique())
            },
            "inter_rater_reliability": "not available (single rater)",
            "score2_with_unsupported_date_count": int(score2_with_unsup_date),
        }
        if len(valid_scores)
        else None
    )
    return report


# ---------------------------------------------------------------------------
# Exploratory threshold sensitivity analysis
# ---------------------------------------------------------------------------

def threshold_sensitivity(
    bb_subset: pd.DataFrame,
    preds_map: Dict[str, Sequence[str]],
    thresholds: Sequence[float] = (0.005, 0.010, 0.020),
) -> Dict[str, Any]:
    """
    [EXPLORATORY] Evaluates how directional Accuracy, Macro-F1, and Balanced Accuracy
    change when the ternary Flat band is varied across +/-0.5%, +/-1.0% (pre-specified),
    and +/-2.0% on the held-out test window. Net Sharpe is invariant to the label band
    for fixed predictions because positions and realized returns do not depend on the band.
    """
    returns = bb_subset["forward_5d_return"].astype(float).tolist()
    results: Dict[str, Any] = {"exploratory": True, "n": int(len(bb_subset)), "bands": {}}
    for thr in thresholds:
        band_key = f"+/-{thr * 100:.1f}%"
        y_band = [label_from_return(r, up_threshold=thr, down_threshold=-thr) for r in returns]
        yt = _encode(y_band, "y_band")
        gold_dist = {lbl: int((yt == i).sum()) for i, lbl in enumerate(LABELS)}
        sys_out: Dict[str, Any] = {}
        for name, y_pred in preds_map.items():
            yp = _encode(y_pred, name)
            sys_out[name] = {
                "accuracy": float(_accuracy(yt, yp)),
                "macro_f1": float(_macro_f1(yt, yp)),
                "balanced_accuracy": _balanced_accuracy(yt, yp),
            }
        results["bands"][band_key] = {
            "threshold": float(thr),
            "prespecified": abs(thr - 0.010) < 1e-9,
            "gold_distribution": gold_dist,
            "systems": sys_out,
        }
    return results


# ---------------------------------------------------------------------------
# Power / sample-size diagnostic
# ---------------------------------------------------------------------------

def power_diagnostic(n_events: int, n_down: int, n_discordant_finrag_norag: int) -> Dict[str, Any]:
    """
    Back-of-the-envelope asymptotic power/precision diagnostic for the held-out test set.
    Under i.i.d. normal trade returns around SR=0, SE(Sharpe_ann) ~= sqrt(EVENTS_PER_YEAR / n).
    """
    se_sharpe_null = math.sqrt(EVENTS_PER_YEAR / n_events)
    # 80% power, two-sided alpha=0.05 -> z_{0.975} + z_{0.80} = 1.95996 + 0.84162 = 2.80158
    mde_sharpe_80pct = 2.80158 * se_sharpe_null
    return {
        "n_events": int(n_events),
        "n_down": int(n_down),
        "n_discordant_finrag_vs_norag": int(n_discordant_finrag_norag),
        "approx_sharpe_se_at_zero": float(se_sharpe_null),
        "approx_80pct_power_mde_sharpe_two_sided": float(mde_sharpe_80pct),
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _fmt(x: float, digits: int = 3) -> str:
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def _fmt_ci(point: float, ci: list) -> str:
    return f"{_fmt(point)} [{_fmt(ci[0])}, {_fmt(ci[1])}]"


def _fmt_rate(x: Optional[float], n: Optional[int] = None) -> str:
    if x is None:
        return "n/a"
    if not n:
        return f"{x * 100:.1f}%"
    return f"{int(round(x * n))}/{n} ({x * 100:.1f}%)"


# ---------------------------------------------------------------------------
# Chronological Hold-out Evaluation (Primary + Exploratory)
# ---------------------------------------------------------------------------

def chronological_holdout(
    bb: pd.DataFrame,
    preds: Dict[str, Sequence[str]],
    llm_rows: Dict[str, pd.DataFrame],
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Chronological split:
      - Development: 16 Beige Books with query date < 2024-01-01 (2022-01-12 to 2023-11-29).
      - Held-out test: 16 Beige Books with query date >= 2024-01-01 (2024-01-17 to 2025-11-26).
      - Gap from last development outcome_end_date (2023-12-07) to first test query: 41 days.

    Strictly separates:
      (A) Pre-specified primary held-out comparison (stated LLM labels and pre-specified baselines),
          with paired bootstrap 95% CIs and Holm-Bonferroni / Benjamini-Hochberg adjusted p-values.
      (B) Exploratory analyses (development-frozen reversal for BOTH FinRAG and No-RAG, paired
          FinRAG fade minus No-RAG fade, reused full-sample reversal clearly flagged NOT submitted,
          and +/-0.5% / +/-1.0% / +/-2.0% threshold sensitivity).
    """
    from src.baselines import FINRAG, NO_RAG, fade_label
    from tabulate import tabulate

    order = bb["doc_id"].tolist()
    q = pd.to_datetime(bb["public_release_date"])
    dev_mask = q < HOLDOUT_DEV_BEFORE
    test_mask = q >= HOLDOUT_DEV_BEFORE
    dev_ids = bb.loc[dev_mask, "doc_id"].tolist()
    test_ids = bb.loc[test_mask, "doc_id"].tolist()
    if not dev_ids or not test_ids:
        raise ValueError("Chronological split produced an empty development or test window.")
    gap_days = int((q[test_mask].min() - pd.to_datetime(bb.loc[dev_mask, "outcome_end_date"]).max()).days)
    if gap_days <= 5:
        raise ValueError(f"Hold-out gap is {gap_days} days, which does not clear a 5-day outcome window.")

    by_id = {name: pd.Series(vals, index=order) for name, vals in preds.items()}
    y_by = bb.set_index("doc_id")["target_label"]
    r_by = bb.set_index("doc_id")["forward_5d_return"].astype(float)

    def _eval(ids: Sequence[str], labels: Sequence[str]) -> Dict[str, Any]:
        return evaluate_predictions(
            y_by.loc[list(ids)].tolist(),
            list(labels),
            r_by.loc[list(ids)].tolist(),
            n_boot=n_boot,
            seed=seed,
        )

    # 1. Evaluate all pre-specified systems on development and held-out test
    dev_metrics: Dict[str, Dict[str, Any]] = {}
    test_metrics: Dict[str, Dict[str, Any]] = {}
    prespec_rows = []
    for split_name, ids, store in (
        ("development", dev_ids, dev_metrics),
        ("held-out test", test_ids, test_metrics),
    ):
        for system, series in by_id.items():
            m = _eval(ids, series.loc[list(ids)].tolist())
            store[system] = m
            if split_name == "held-out test":
                prespec_rows.append(
                    [
                        system,
                        _fmt_ci(m["accuracy"], m["accuracy_ci95"]),
                        _fmt_ci(m["macro_f1"], m["macro_f1_ci95"]),
                        _fmt(m["balanced_accuracy"]),
                        _fmt_ci(m["sharpe_net"], m["sharpe_net_ci95"]),
                        m["n_trades"],
                        f"{m['cum_net_return'] * 100:.2f}%",
                    ]
                )

    # 2. Paired bootstrap family on held-out test: stated FinRAG minus every pre-specified baseline
    y_test = y_by.loc[test_ids].tolist()
    r_test = r_by.loc[test_ids].tolist()
    finrag_test = by_id[FINRAG].loc[test_ids].tolist()
    norag_test = by_id[NO_RAG].loc[test_ids].tolist()

    # Order the baseline comparison family with No-RAG and Always Up first
    other_systems = [s for s in by_id if s != FINRAG]
    priority = [NO_RAG, "Always Up (long only)", "Majority (expanding)"]
    baseline_family = [s for s in priority if s in other_systems] + [
        s for s in other_systems if s not in priority
    ]

    paired_raw: Dict[str, Dict[str, Any]] = {}
    for bname in baseline_family:
        paired_raw[bname] = paired_bootstrap(
            y_test,
            finrag_test,
            by_id[bname].loc[test_ids].tolist(),
            r_test,
            n_boot=n_boot,
            seed=seed,
        )

    # Multiple-comparison corrections across the pre-specified baseline family (per metric)
    for m in METRICS:
        raw_p = [paired_raw[b][m]["p_value"] for b in baseline_family]
        p_holm = holm_bonferroni(raw_p)
        p_bh = benjamini_hochberg(raw_p)
        for b, ph, pb_adj in zip(baseline_family, p_holm, p_bh):
            paired_raw[b][m]["p_holm"] = ph
            paired_raw[b][m]["p_bh"] = pb_adj

    # 3. Exploratory analyses: development-frozen reversal (FinRAG & No-RAG) + reused full-sample
    stated_dev = by_id[FINRAG].loc[dev_ids]
    faded_dev = stated_dev.map(fade_label)
    dev_stated = dev_metrics[FINRAG]
    dev_faded = _eval(dev_ids, faded_dev.tolist())
    use_fade = dev_faded["sharpe_net"] > dev_stated["sharpe_net"]
    locked = (
        "exploratory fade (Up traded as Down; not the submitted system)"
        if use_fade
        else "stated label"
    )

    exploratory_systems: Dict[str, Dict[str, Any]] = {}
    for split_name, ids in (("development", dev_ids), ("held-out test", test_ids), ("full_reused_not_submitted", order)):
        exploratory_systems[split_name] = {}
        for llm_name in (FINRAG, NO_RAG):
            faded_labels = by_id[llm_name].loc[list(ids)].map(fade_label).tolist()
            exploratory_systems[split_name][f"{llm_name} (exploratory fade)"] = _eval(ids, faded_labels)

    finrag_fade_test = by_id[FINRAG].loc[test_ids].map(fade_label).tolist()
    norag_fade_test = by_id[NO_RAG].loc[test_ids].map(fade_label).tolist()
    always_up_test = by_id["Always Up (long only)"].loc[test_ids].tolist()
    vote_name = next(name for name in by_id if name.startswith("Retrieval vote"))
    vote_test = by_id[vote_name].loc[test_ids].tolist()

    exploratory_paired = {
        "finrag_fade_minus_norag_fade": paired_bootstrap(
            y_test, finrag_fade_test, norag_fade_test, r_test, n_boot=n_boot, seed=seed
        ),
        "finrag_fade_minus_always_up": paired_bootstrap(
            y_test, finrag_fade_test, always_up_test, r_test, n_boot=n_boot, seed=seed
        ),
        "finrag_fade_minus_retrieval_vote": paired_bootstrap(
            y_test, finrag_fade_test, vote_test, r_test, n_boot=n_boot, seed=seed
        ),
    }

    # 4. Exploratory threshold sensitivity on held-out test
    test_bb = bb.loc[test_mask].reset_index(drop=True)
    thr_preds = {
        "FinRAG (stated)": finrag_test,
        "No-RAG LLM (stated)": norag_test,
        "Always Up (long only)": always_up_test,
        "FinRAG (exploratory fade)": finrag_fade_test,
        "No-RAG LLM (exploratory fade)": norag_fade_test,
    }
    thr_sens = threshold_sensitivity(test_bb, thr_preds)

    # 5. Statistical power / sample-size diagnostic
    n_down_test = int((pd.Series(y_test) == "Down").sum())
    n_disc = int(sum(a != b for a, b in zip(finrag_test, norag_test)))
    pwr = power_diagnostic(len(test_ids), n_down_test, n_disc)

    # --- Printing ---
    print("\n" + "=" * 96)
    print("PRE-SPECIFIED CHRONOLOGICAL HOLD-OUT EVALUATION (2024-01-17 to 2025-11-26, n=16)")
    print(
        f"Development: {len(dev_ids)} Beige Books (< {HOLDOUT_DEV_BEFORE}, gold={dev_metrics[FINRAG]['gold_distribution']}). "
        f"Held-out test: {len(test_ids)} Beige Books (gold={test_metrics[FINRAG]['gold_distribution']}). "
        f"Gap from last dev outcome_end to first test query: {gap_days} days."
    )
    print(
        tabulate(
            prespec_rows,
            headers=[
                "Pre-specified System",
                "Accuracy [95% CI]",
                "Macro-F1 [95% CI]",
                "Bal. Acc.",
                "Net Sharpe [95% CI]",
                "Trades",
                "Cum. Net",
            ],
            tablefmt="github",
        )
    )

    # Per-class precision/recall/F1 + confusion matrix for FinRAG vs No-RAG on held-out test
    print("\nHeld-out Per-Class Precision / Recall / F1 and Confusion Matrices (n=16; Up=6, Down=2, Flat=8):")
    pc_rows = []
    for sys_label in (FINRAG, NO_RAG, "Always Up (long only)", "Majority (expanding)"):
        m = test_metrics[sys_label]
        pc = m["per_class"]
        pc_rows.append(
            [
                sys_label,
                f"{pc['Up']['precision']:.3f}/{pc['Up']['recall']:.3f}/{pc['Up']['f1']:.3f}",
                f"{pc['Down']['precision']:.3f}/{pc['Down']['recall']:.3f}/{pc['Down']['f1']:.3f}",
                f"{pc['Flat']['precision']:.3f}/{pc['Flat']['recall']:.3f}/{pc['Flat']['f1']:.3f}",
                f"{m['balanced_accuracy']:.3f}",
                str(m["confusion_matrix"]["matrix"]),
            ]
        )
    print(
        tabulate(
            pc_rows,
            headers=[
                "System (Held-out Test)",
                "Up (P/R/F1)",
                "Down (P/R/F1)",
                "Flat (P/R/F1)",
                "Bal. Acc.",
                "CM [rows=gold U/D/F]",
            ],
            tablefmt="github",
        )
    )

    # Paired bootstrap table with multiple-comparison correction
    print(
        "\nHeld-out Paired Bootstrap: Stated FinRAG minus each pre-specified baseline (n=16, 10,000 resamples)\n"
        "Note: p is the one-sided bootstrap proportion P*(boot_A - boot_B <= 0), i.e., share of resamples\n"
        "where FinRAG is not strictly better than the baseline (not a two-sided asymptotic p-value).\n"
        "Adjusted p-values apply Holm-Bonferroni (FWER) and Benjamini-Hochberg (FDR) across the baseline family."
    )
    pair_table = []
    for bname in baseline_family:
        pb = paired_raw[bname]
        pair_table.append(
            [
                f"FinRAG - {bname}",
                f"{_fmt_ci(pb['accuracy']['diff'], pb['accuracy']['diff_ci95'])} (p={_fmt(pb['accuracy']['p_value'])}, H={_fmt(pb['accuracy']['p_holm'])}, BH={_fmt(pb['accuracy']['p_bh'])})",
                f"{_fmt_ci(pb['macro_f1']['diff'], pb['macro_f1']['diff_ci95'])} (p={_fmt(pb['macro_f1']['p_value'])}, H={_fmt(pb['macro_f1']['p_holm'])}, BH={_fmt(pb['macro_f1']['p_bh'])})",
                f"{_fmt_ci(pb['sharpe_net']['diff'], pb['sharpe_net']['diff_ci95'])} (p={_fmt(pb['sharpe_net']['p_value'])}, H={_fmt(pb['sharpe_net']['p_holm'])}, BH={_fmt(pb['sharpe_net']['p_bh'])})",
            ]
        )
    print(
        tabulate(
            pair_table,
            headers=["Comparison", "Accuracy diff [95% CI] (p, Holm, BH)", "Macro-F1 diff [95% CI] (p, Holm, BH)", "Net Sharpe diff [95% CI] (p, Holm, BH)"],
            tablefmt="github",
        )
    )

    print(
        f"\nStatistical Power / Precision Note: n={pwr['n_events']} held-out events "
        f"(only {pwr['n_down']} gold Down; {pwr['n_discordant_finrag_vs_norag']}/16 discordant FinRAG vs No-RAG calls). "
        f"Approximate single-strategy Sharpe SE at SR=0 is {pwr['approx_sharpe_se_at_zero']:.3f} "
        f"(80%-power two-sided MDE ~= {pwr['approx_80pct_power_mde_sharpe_two_sided']:.2f}). "
        "This null result means no statistically significant evidence of improvement; "
        "it does not certify equivalence or rule out small effects."
    )

    # Exploratory subsection
    print("\n" + "-" * 96)
    print("[EXPLORATORY ANALYSES — NOT PRE-SPECIFIED; SEPARATE FROM PRIMARY HYPOTHESIS]")
    print(
        f"Development-window rule selection (2022-2023, n=16): stated FinRAG Sharpe "
        f"{_fmt_ci(dev_stated['sharpe_net'], dev_stated['sharpe_net_ci95'])} vs exploratory fade "
        f"{_fmt_ci(dev_faded['sharpe_net'], dev_faded['sharpe_net_ci95'])} -> frozen rule: {locked}."
    )
    exp_rows = []
    for split_label, split_key in (
        ("Development (n=16)", "development"),
        ("Held-out test (n=16)", "held-out test"),
        ("Full sample [REUSED, NOT SUBMITTED] (n=32)", "full_reused_not_submitted"),
    ):
        for name, m in exploratory_systems[split_key].items():
            exp_rows.append(
                [
                    split_label,
                    name,
                    _fmt_ci(m["accuracy"], m["accuracy_ci95"]),
                    _fmt_ci(m["macro_f1"], m["macro_f1_ci95"]),
                    _fmt(m["balanced_accuracy"]),
                    _fmt_ci(m["sharpe_net"], m["sharpe_net_ci95"]),
                ]
            )
    print(
        tabulate(
            exp_rows,
            headers=["Split", "Exploratory System", "Accuracy [95% CI]", "Macro-F1 [95% CI]", "Bal. Acc.", "Net Sharpe [95% CI]"],
            tablefmt="github",
        )
    )
    for label, key in (
        ("Exploratory FinRAG fade minus Exploratory No-RAG fade", "finrag_fade_minus_norag_fade"),
        ("Exploratory FinRAG fade minus Always Up", "finrag_fade_minus_always_up"),
        ("Exploratory FinRAG fade minus Retrieval vote", "finrag_fade_minus_retrieval_vote"),
    ):
        pb = exploratory_paired[key]
        print(
            f"[EXPLORATORY] Held-out paired, {label}: "
            f"Acc {_fmt_ci(pb['accuracy']['diff'], pb['accuracy']['diff_ci95'])} (p={_fmt(pb['accuracy']['p_value'])}); "
            f"Macro-F1 {_fmt_ci(pb['macro_f1']['diff'], pb['macro_f1']['diff_ci95'])} (p={_fmt(pb['macro_f1']['p_value'])}); "
            f"Sharpe {_fmt_ci(pb['sharpe_net']['diff'], pb['sharpe_net']['diff_ci95'])} (p={_fmt(pb['sharpe_net']['p_value'])})"
        )

    print("\n[EXPLORATORY] Label-Band Threshold Sensitivity on Held-out Test (n=16; Net Sharpe invariant):")
    thr_rows = []
    for band_key, binfo in thr_sens["bands"].items():
        tag = f"{band_key} (pre-spec.)" if binfo["prespecified"] else f"{band_key} (expl.)"
        for sname, sm in binfo["systems"].items():
            thr_rows.append([tag, str(binfo["gold_distribution"]), sname, f"{sm['accuracy']:.3f}", f"{sm['macro_f1']:.3f}", f"{sm['balanced_accuracy']:.3f}"])
    print(
        tabulate(
            thr_rows,
            headers=["Band", "Gold U/D/F", "System", "Accuracy", "Macro-F1", "Bal. Acc."],
            tablefmt="github",
        )
    )
    print("Recall@k and MRR are not reported because retrieval relevance grades were not pre-specified.")
    print("=" * 96)

    locked_test_m = exploratory_systems["held-out test"][f"{FINRAG} (exploratory fade)"] if use_fade else test_metrics[FINRAG]
    test_ci = locked_test_m["sharpe_net_ci95"]
    clears_zero = bool(np.isfinite(test_ci[0]) and test_ci[0] > 0)

    return {
        "dev_before": HOLDOUT_DEV_BEFORE,
        "n_dev": len(dev_ids),
        "n_test": len(test_ids),
        "gap_days": gap_days,
        "dev_systems": dev_metrics,
        "test_systems": test_metrics,
        "test_paired_vs_finrag": paired_raw,
        "baseline_family_order": baseline_family,
        "power_diagnostic": pwr,
        "exploratory": {
            "locked_rule": locked,
            "heldout_sharpe_ci_above_zero": clears_zero,
            "dev_stated_sharpe": dev_stated["sharpe_net"],
            "dev_faded_sharpe": dev_faded["sharpe_net"],
            "test_locked_sharpe": locked_test_m["sharpe_net"],
            "test_locked_sharpe_ci95": test_ci,
            "test_locked_accuracy": locked_test_m["accuracy"],
            "systems": exploratory_systems,
            "paired_test": exploratory_paired,
            "threshold_sensitivity": thr_sens,
        },
    }


def print_leakage_and_availability(df: pd.DataFrame, rag: Any, k: int = 3) -> Dict[str, Any]:
    """Log the ungated diagnostic and the 17 January 2024 availability audit."""
    from src.leakage_test import leakage_slot_counts

    audit = leakage_slot_counts(df, rag, k=k)
    rate = (100.0 * audit["ungated_leaked"] / audit["ungated_slots"]) if audit["ungated_slots"] else 0.0
    print(
        f"\nLEAKAGE DIAGNOSTIC (not a trading baseline): "
        f"gated {audit['gated_leaked']}/{audit['gated_slots']} leaked slots; "
        f"ungated {audit['ungated_leaked']}/{audit['ungated_slots']} ({rate:.1f}%)."
    )
    query = "2024-01-17"
    bb = df[(df["source"] == "BeigeBook") & (df["public_release_date"].astype(str) == query)]
    if bb.empty:
        print(f"AUDIT BB_{query.replace('-', '_')}: query not in the dataset.")
        return audit
    row = bb.iloc[0]
    retrieved = rag.retrieve_context(query_date=query, query_text=str(row["text"]), k=k)
    max_pub = pd.to_datetime(retrieved["public_release_date"]).max().strftime("%Y-%m-%d")
    max_out = pd.to_datetime(retrieved["outcome_end_date"]).max().strftime("%Y-%m-%d")
    print(
        f"AUDIT {row['doc_id']}: retrieved {', '.join(retrieved['doc_id'].astype(str).tolist())}; "
        f"max public_release_date {max_pub}; max outcome_end_date {max_out} "
        f"(both before {query})."
    )
    if not (pd.to_datetime(retrieved["public_release_date"]) < query).all():
        raise AssertionError("Audit failed: a retrieved Greenbook was not yet public.")
    if not (pd.to_datetime(retrieved["outcome_end_date"]) < query).all():
        raise AssertionError("Audit failed: a retrieved outcome window was still open.")
    audit["audit_2024_01_17"] = {
        "query_doc_id": str(row["doc_id"]),
        "query_date": query,
        "gold_label": str(row["target_label"]),
        "forward_5d_return": float(row["forward_5d_return"]),
        "max_public_release_date": max_pub,
        "max_outcome_end_date": max_out,
        "retrieved": retrieved[
            ["doc_id", "meeting_date", "public_release_date", "outcome_end_date", "target_label", "l2_distance"]
        ].to_dict(orient="records"),
    }
    return audit


def main(argv: Optional[Sequence[str]] = None) -> None:
    import os

    from tabulate import tabulate

    from src.baselines import (
        FINRAG,
        run_constant,
        run_finbert,
        run_historical,
        run_llm_system,
        run_majority,
        run_retrieval_vote,
    )
    from src.data_ingestion import DATA_DIR, OUTPUT_CSV_PATH
    from src.rag_pipeline import TimeGatedGreenBookRAG

    parser = argparse.ArgumentParser(description="Score GreenBook-FinRAG baselines and LLM systems.")
    parser.add_argument("--data", default=OUTPUT_CSV_PATH, help="processed_dataset.csv path")
    parser.add_argument("--skip-finbert", action="store_true", help="skip the FinBERT baseline")
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="run FinRAG and No-RAG through Ollama now (resumable) and save them to --llm-out",
    )
    parser.add_argument(
        "--llm-out",
        default=os.path.join(DATA_DIR, "llm_predictions.csv"),
        help="CSV that --with-llm writes predictions and rationales to",
    )
    parser.add_argument("--predictions", help="score LLM predictions saved earlier by --with-llm")
    parser.add_argument("--k", type=int, default=3, help="Greenbooks retrieved per Beige Book")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", help="optional path to write all metrics as JSON")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.data)
    bb = df[df["source"] == "BeigeBook"].reset_index(drop=True)
    doc_ids = bb["doc_id"].tolist()
    y_true = bb["target_label"].tolist()
    returns = bb["forward_5d_return"].astype(float).tolist()
    print(
        f"Beige Books: {len(bb)} ({bb['public_release_date'].min()} -> {bb['public_release_date'].max()}) | "
        f"gold labels: {bb['target_label'].value_counts().to_dict()}"
    )

    rag = TimeGatedGreenBookRAG(df)
    systems = {
        "Majority (expanding)": run_majority(df),
        "Always Up (long only)": run_constant(df, "Up"),
        "Historical (momentum, c2c)": run_historical(df, mode="momentum", price_basis="close_to_close"),
        "Historical (reversal, c2c)": run_historical(df, mode="reversal", price_basis="close_to_close"),
    }
    if "hist_return_open_to_open" in df.columns:
        systems["Historical (momentum, o2o)"] = run_historical(
            df, mode="momentum", price_basis="open_to_open"
        )
        systems["Historical (reversal, o2o)"] = run_historical(
            df, mode="reversal", price_basis="open_to_open"
        )
    systems[f"Retrieval vote (k={args.k})"] = run_retrieval_vote(df, rag_engine=rag, k=args.k)
    if not args.skip_finbert:
        systems["FinBERT (zero-shot)"] = run_finbert(df)

    if args.with_llm:
        try:
            for use_retrieval in (True, False):
                run_llm_system(df, use_retrieval=use_retrieval, rag_engine=rag, k=args.k, out_path=args.llm_out)
            print(f"Saved LLM predictions and rationales to {args.llm_out}")
            args.predictions = args.llm_out
        except NotImplementedError as exc:
            print(f"[SKIP] LLM systems: {exc}")

    llm_rows: Dict[str, pd.DataFrame] = {}
    if args.predictions:
        llm_rows = load_llm_predictions(
            args.predictions, doc_ids, dict(zip(bb["doc_id"], bb["public_release_date"].astype(str)))
        )
        for system, rows in llm_rows.items():
            systems[system] = pd.Series(rows["prediction"].tolist(), index=rows["doc_id"])

    preds = {name: s.loc[doc_ids].tolist() for name, s in systems.items()}
    rows, all_metrics = [], {
        "config": {
            "n_beigebooks": int(len(bb)),
            "k": int(args.k),
            "n_boot": int(args.n_boot),
            "seed": int(args.seed),
            "transaction_cost_bps": float(TRANSACTION_COST * 1e4),
            "transaction_cost_basis": "round-trip per active 5-day position (5 bps entry + 5 bps exit; 0 bps when Flat)",
            "sharpe_annualization": f"sqrt({EVENTS_PER_YEAR})",
            "risk_free_rate": 0.0,
            "holdout_dev_before": HOLDOUT_DEV_BEFORE,
        },
        "full_sample_systems": {},
    }
    for name, y_pred in preds.items():
        m = evaluate_predictions(y_true, y_pred, returns, n_boot=args.n_boot, seed=args.seed)
        all_metrics["full_sample_systems"][name] = m
        rows.append(
            [
                name,
                _fmt_ci(m["accuracy"], m["accuracy_ci95"]),
                _fmt_ci(m["macro_f1"], m["macro_f1_ci95"]),
                _fmt(m["balanced_accuracy"]),
                _fmt_ci(m["sharpe_net"], m["sharpe_net_ci95"]),
                _fmt(m["sharpe_gross"]),
                m["n_trades"],
                f"{m['cum_net_return'] * 100:.2f}%",
            ]
        )
    print("\nFull-Sample Summary (n=32, 2022-01-12 to 2025-11-26; see held-out split below for primary test):")
    print(
        tabulate(
            rows,
            headers=[
                "System",
                "Accuracy [95% CI]",
                "Macro-F1 [95% CI]",
                "Bal. Acc.",
                "Sharpe net [95% CI]",
                "Sharpe gross",
                "Trades",
                "Cum. net",
            ],
            tablefmt="github",
        )
    )
    print(
        f"\nSharpe annualized with sqrt({EVENTS_PER_YEAR}) (one 5-day trade per Beige Book, rf=0), "
        f"{TRANSACTION_COST * 1e4:.0f} bps round-trip per active position; {args.n_boot} event bootstrap resamples (seed={args.seed})."
    )

    if FINRAG in preds:
        pair_rows, all_metrics["full_sample_paired_vs_finrag"] = [], {}
        for name, y_pred in preds.items():
            if name == FINRAG:
                continue
            pb = paired_bootstrap(y_true, preds[FINRAG], y_pred, returns, n_boot=args.n_boot, seed=args.seed)
            all_metrics["full_sample_paired_vs_finrag"][name] = pb
            pair_rows.append(
                [f"FinRAG - {name}"]
                + [f"{_fmt_ci(pb[m]['diff'], pb[m]['diff_ci95'])}  p={_fmt(pb[m]['p_value'])}" for m in METRICS]
            )
        print(
            "\nFull-sample paired bootstrap, FinRAG minus each system "
            "(p = one-sided share of resamples where FinRAG is not better):"
        )
        print(
            tabulate(
                pair_rows,
                headers=["Comparison", "Accuracy diff", "Macro-F1 diff", "Sharpe net diff"],
                tablefmt="github",
            )
        )

        vote_name = f"Retrieval vote (k={args.k})"
        agree_flags = [a == b for a, b in zip(preds[FINRAG], preds[vote_name])]
        agree = float(np.mean(agree_flags))
        all_metrics["finrag_agrees_with_retrieval_vote"] = {
            "count": int(sum(agree_flags)),
            "total": int(len(agree_flags)),
            "rate": agree,
        }
        print(
            f"\nFinRAG agrees with the retrieved Greenbooks' majority label in "
            f"{sum(agree_flags)}/{len(agree_flags)} Beige Books ({agree * 100:.1f}%)."
        )

    if llm_rows:
        rat_rows, all_metrics["rationales"] = [], {}
        for system, rows_df in llm_rows.items():
            rep = rationale_report(rows_df, df, embedder=rag.embedder)
            all_metrics["rationales"][system] = rep
            invalid = int(
                (rows_df.get("valid", pd.Series(["True"] * len(rows_df))).astype(str).str.lower() != "true").sum()
            )
            hs = rep["human_scores"]
            sh = rep["semantic_heuristic"]
            ctx_note = "" if rep["has_retrieved_context"] else " (struct. 0)"
            rat_rows.append(
                [
                    system,
                    f"{invalid}/{len(rows_df)}",
                    _fmt_rate(rep["cites_retrieved_doc_rate"], rep["n"]) + ctx_note,
                    _fmt_rate(rep["fabricated_doc_id_tag_rate"], rep["n"]),
                    _fmt_rate(rep["unsupported_date_rate"], rep["n"]),
                    _fmt_rate(rep["future_date_rate"], rep["n"]),
                    _fmt_rate(sh["ungrounded_pct_rate"], rep["n"]),
                    _fmt(sh["mean_max_cosine_to_retrieved_gb"]),
                    "not rated" if hs is None else f"{hs['mean']:.2f} (1 rater, n={hs['n_rated']})",
                ]
            )
        print("\nRationale Audit (TA Rule 6, separate from directional accuracy; three distinct layers):")
        print(
            tabulate(
                rat_rows,
                headers=[
                    "System",
                    "Invalid",
                    "L1: Cites Retr. ID",
                    "L1: Fabr. doc_id Tag",
                    "L2: Unsup. ISO Date",
                    "L2: Future Date",
                    "L3(heur): Ungr. %",
                    "L3(heur): GB Cos",
                    "L3(human): Score (0-2)",
                ],
                tablefmt="github",
            )
        )
        holdout = chronological_holdout(
            bb, preds, llm_rows, n_boot=args.n_boot, seed=args.seed
        )
        all_metrics["chronological_holdout"] = holdout

    all_metrics["leakage"] = print_leakage_and_availability(df, rag, k=args.k)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(all_metrics, fh, indent=2)
        print(f"Saved metrics to {args.out}")


if __name__ == "__main__":
    main()
