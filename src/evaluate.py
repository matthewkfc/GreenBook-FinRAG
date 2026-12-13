"""
src/evaluate.py
Evaluation & trading simulation for GreenBook-FinRAG (owner: Charles).

TA rules enforced:
- Rule 6: rationales are scored by evaluate_rationales(), separately from direction accuracy.
- Rule 7: positions Up -> +1 (Long), Down -> -1 (Short), Flat -> 0 (cash). Entry at the T+1
  Open is already built into forward_5d_return; each active position pays 10 bps (0.0010).

Metrics: Accuracy, Macro-F1 over (Up, Down, Flat), annualized Sharpe net of costs, and
percentile bootstrap 95% CIs. paired_bootstrap() compares two systems on the same resamples.

Sharpe annualization: each Beige Book is one non-overlapping 5-day trade and there are
8 releases a year, with the strategy in cash in between. Annual Sharpe is therefore
per-trade Sharpe * sqrt(8), not sqrt(252/5). The risk-free rate is taken as 0.
Beige Book windows are about six weeks apart and do not overlap, which is why an i.i.d.
bootstrap over events is reasonable here.

Usage:
  python -m src.evaluate                      # all baselines on data/processed_dataset.csv
  python -m src.evaluate --with-llm           # also run FinRAG + No-RAG via Ollama, saved to
                                              # data/llm_predictions.csv (resumable)
  python -m src.evaluate --predictions data/llm_predictions.csv
                                              # score a saved LLM run (no Ollama needed): paired
                                              # bootstrap vs FinRAG and rationale checks
Add 0-2 ratings in the human_score column of the predictions CSV and they are summarized too.
"""

import argparse
import json
import re
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from src.baselines import LABELS, label_from_return

POSITION = {"Up": 1, "Down": -1, "Flat": 0}
TRANSACTION_COST = 0.0010
EVENTS_PER_YEAR = 8
N_BOOT = 10_000
SEED = 42
METRICS = ("accuracy", "macro_f1", "sharpe_net")

DOC_ID_RE = re.compile(r"\b(?:GB|BB)_\d{4}_\d{2}_\d{2}\b")
ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


# ---------------------------------------------------------------------------
# Input checks and building blocks
# ---------------------------------------------------------------------------

def _encode(labels: Sequence[str], name: str) -> np.ndarray:
    labels = [str(x) for x in labels]
    unknown = sorted(set(labels) - set(LABELS))
    if unknown:
        raise ValueError(f"{name} contains labels outside {LABELS}: {unknown}")
    return np.array([LABELS.index(x) for x in labels], dtype=np.int64)


def _prepare(y_true, y_pred, returns):
    if not (len(y_true) == len(y_pred) == len(returns)):
        raise ValueError(
            f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}, returns={len(returns)}"
        )
    if len(y_true) == 0:
        raise ValueError("Nothing to evaluate: inputs are empty.")
    r = np.asarray(returns, dtype=float)
    # Guard against misaligned inputs: every gold label must match its own return.
    implied = [label_from_return(x) for x in r]
    mismatched = [i for i, (a, b) in enumerate(zip(y_true, implied)) if str(a) != b]
    if mismatched:
        raise ValueError(
            f"{len(mismatched)} y_true labels disagree with their returns (first index "
            f"{mismatched[0]}); y_true, y_pred and returns are probably misaligned."
        )
    return _encode(y_true, "y_true"), _encode(y_pred, "y_pred"), r


def strategy_returns(y_pred: Sequence[str], returns: Sequence[float], cost: float = TRANSACTION_COST) -> np.ndarray:
    """Per-event net return: position * forward_5d_return - cost * |position|."""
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


def _sharpe(net: np.ndarray, periods_per_year: float) -> np.ndarray:
    """Annualized Sharpe; NaN when there is no variation (e.g. always Flat)."""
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


def _ci(samples: np.ndarray, alpha: float):
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(finite, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [float(lo), float(hi)]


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
    Directional metrics (Accuracy, Macro-F1), trading metrics (net Sharpe at 10 bps per
    active position, plus gross Sharpe and cumulative return for context), and bootstrap
    95% CIs for Accuracy, Macro-F1 and net Sharpe.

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
            "sharpe_gross": float(gross),
            "n_trades": int(np.count_nonzero(_positions(yp))),
            "cum_net_return": float(np.prod(1.0 + net) - 1.0),
            "pred_distribution": {lbl: int((yp == i).sum()) for i, lbl in enumerate(LABELS)},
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
    events, so event difficulty cancels out. For each metric returns the observed
    difference, its 95% CI, and p_value = share of resamples where A does not beat B
    (one-sided).
    """
    yt, ya, r = _prepare(y_true, pred_a, returns)
    _, yb, _ = _prepare(y_true, pred_b, returns)
    point_a = _metric_arrays(yt, ya, r, cost, periods_per_year)
    point_b = _metric_arrays(yt, yb, r, cost, periods_per_year)

    idx = np.random.default_rng(seed).integers(0, len(yt), size=(n_boot, len(yt)))
    boot_a = _metric_arrays(yt[idx], ya[idx], r[idx], cost, periods_per_year)
    boot_b = _metric_arrays(yt[idx], yb[idx], r[idx], cost, periods_per_year)

    out = {}
    for m in METRICS:
        diff = boot_a[m] - boot_b[m]
        finite = diff[np.isfinite(diff)]
        out[m] = {
            "diff": float(point_a[m] - point_b[m]),
            "diff_ci95": _ci(diff, 0.05),
            "p_value": float((finite <= 0).mean()) if finite.size else float("nan"),
        }
    return out


def evaluate_rationales(
    rationales: Sequence[str],
    retrieved_docs_list: Sequence[Any],
    query_dates: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    TA Rule 6: automatic rationale checks, kept separate from direction accuracy.

    rationales[i] is the LLM rationale for event i; retrieved_docs_list[i] is what was
    retrieved for it (the DataFrame from retrieve_context, or a list of doc_ids).
    query_dates[i] (optional) is that Beige Book's release date.

    Per-rationale checks:
    - cites_retrieved: cites at least one doc_id that was actually retrieved.
    - hallucinated_ids: doc_ids cited but not retrieved for this event.
    - unsupported_dates: YYYY-MM-DD dates that are neither the query date nor a date in the
      retrieved docs' metadata.
    - future_dates: dates after the query date, a sign of look-ahead (needs query_dates).
    Only ISO dates are checked; phrases such as "March 2015" are not parsed. The human
    0-2 faithfulness scores are collected separately.
    """
    if len(rationales) != len(retrieved_docs_list):
        raise ValueError("rationales and retrieved_docs_list must have the same length.")
    if query_dates is not None and len(query_dates) != len(rationales):
        raise ValueError("query_dates must have the same length as rationales.")

    items = []
    for i, (text, docs) in enumerate(zip(rationales, retrieved_docs_list)):
        text = "" if text is None else str(text)
        if isinstance(docs, pd.DataFrame):
            retrieved_ids = set(docs["doc_id"].astype(str)) if "doc_id" in docs else set()
            date_cols = [c for c in ("meeting_date", "public_release_date", "outcome_end_date") if c in docs]
            known_dates = set(docs[date_cols].astype(str).to_numpy().ravel()) if date_cols else set()
        else:
            retrieved_ids, known_dates = {str(d) for d in (docs or [])}, set()

        q_date = str(query_dates[i]) if query_dates is not None else None
        if q_date:
            known_dates.add(q_date)

        cited = set(DOC_ID_RE.findall(text))
        dates = set(ISO_DATE_RE.findall(text))
        future = sorted(d for d in dates if q_date and d > q_date)
        items.append(
            {
                "index": i,
                "empty": not text.strip(),
                "cited_ids": sorted(cited),
                "cites_retrieved": bool(cited & retrieved_ids),
                "hallucinated_ids": sorted(cited - retrieved_ids),
                "unsupported_dates": sorted(dates - known_dates),
                "future_dates": future,
            }
        )

    n = len(items)

    def rate(key: str) -> Optional[float]:
        return float(np.mean([bool(it[key]) for it in items])) if n else None

    return {
        "n": n,
        "empty_rate": rate("empty"),
        "cites_retrieved_doc_rate": rate("cites_retrieved"),
        "hallucinated_doc_id_rate": rate("hallucinated_ids"),
        "unsupported_date_rate": rate("unsupported_dates"),
        "future_date_rate": rate("future_dates") if query_dates is not None else None,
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


def rationale_report(rows: pd.DataFrame, df: pd.DataFrame) -> Dict[str, Any]:
    """evaluate_rationales() for one saved LLM system, looking up each retrieved doc's dates in df."""
    meta = df.drop_duplicates("doc_id").set_index("doc_id")
    docs_list = []
    for ids in rows.get("retrieved_ids", pd.Series([""] * len(rows))):
        id_list = [d for d in str(ids).split(";") if d]
        docs_list.append(meta.reindex(id_list).rename_axis("doc_id").reset_index())
    report = evaluate_rationales(rows["rationale"].tolist(), docs_list, rows["query_date"].tolist())

    scores = pd.to_numeric(rows.get("human_score", pd.Series(dtype=str)), errors="coerce").dropna()
    report["human_scores"] = (
        {
            "n_rated": int(len(scores)),
            "mean": float(scores.mean()),
            "distribution": {str(int(s)): int((scores == s).sum()) for s in sorted(scores.unique())},
        }
        if len(scores)
        else None
    )
    return report


# ---------------------------------------------------------------------------
# CLI: score baselines and, optionally, the LLM systems on the processed dataset
# ---------------------------------------------------------------------------

def _fmt(x: float, digits: int = 3) -> str:
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def _fmt_ci(point: float, ci: list) -> str:
    return f"{_fmt(point)} [{_fmt(ci[0])}, {_fmt(ci[1])}]"


def _fmt_rate(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def main(argv: Optional[Sequence[str]] = None) -> None:
    import os

    from tabulate import tabulate

    from src.baselines import (
        FINRAG,
        fade_label,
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
        "Historical (momentum)": run_historical(df, mode="momentum"),
        "Historical (reversal)": run_historical(df, mode="reversal"),
        f"Retrieval vote (k={args.k})": run_retrieval_vote(df, rag_engine=rag, k=args.k),
    }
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
            stated = pd.Series(rows["prediction"].tolist(), index=rows["doc_id"])
            systems[f"{system} stated"] = stated
            # Book the faded call. The 10 bps cost does not change sign, so this Sharpe
            # is not the negation of the stated-label Sharpe.
            systems[system] = stated.map(fade_label)

    preds = {name: s.loc[doc_ids].tolist() for name, s in systems.items()}
    rows, all_metrics = [], {"systems": {}}
    for name, y_pred in preds.items():
        m = evaluate_predictions(y_true, y_pred, returns, n_boot=args.n_boot, seed=args.seed)
        all_metrics["systems"][name] = m
        rows.append(
            [
                name,
                _fmt_ci(m["accuracy"], m["accuracy_ci95"]),
                _fmt_ci(m["macro_f1"], m["macro_f1_ci95"]),
                _fmt_ci(m["sharpe_net"], m["sharpe_net_ci95"]),
                _fmt(m["sharpe_gross"]),
                m["n_trades"],
                f"{m['cum_net_return'] * 100:.2f}%",
            ]
        )
    print(
        tabulate(
            rows,
            headers=["System", "Accuracy [95% CI]", "Macro-F1 [95% CI]", "Sharpe net [95% CI]",
                     "Sharpe gross", "Trades", "Cum. net"],
            tablefmt="github",
        )
    )
    print(
        f"\nSharpe annualized with sqrt({EVENTS_PER_YEAR}) (one 5-day trade per Beige Book), "
        f"{TRANSACTION_COST * 1e4:.0f} bps per active position; {args.n_boot} bootstrap resamples."
    )

    if FINRAG in preds:
        pair_rows, all_metrics["paired_vs_finrag"] = [], {}
        for name, y_pred in preds.items():
            if name == FINRAG:
                continue
            pb = paired_bootstrap(y_true, preds[FINRAG], y_pred, returns, n_boot=args.n_boot, seed=args.seed)
            all_metrics["paired_vs_finrag"][name] = pb
            pair_rows.append(
                [f"FinRAG - {name}"]
                + [f"{_fmt_ci(pb[m]['diff'], pb[m]['diff_ci95'])}  p={_fmt(pb[m]['p_value'])}" for m in METRICS]
            )
        print("\nPaired bootstrap, FinRAG minus each system (p = share of resamples where FinRAG is not better):")
        print(tabulate(pair_rows, headers=["Comparison", "Accuracy diff", "Macro-F1 diff", "Sharpe net diff"],
                       tablefmt="github"))

        vote_name = f"Retrieval vote (k={args.k})"
        stated = preds.get(f"{FINRAG} stated", preds[FINRAG])
        agree = float(np.mean([a == b for a, b in zip(stated, preds[vote_name])]))
        all_metrics["finrag_agrees_with_retrieval_vote"] = agree
        print(f"\nFinRAG agrees with the retrieved Greenbooks' majority label in {agree * 100:.0f}% of Beige Books.")

    if llm_rows:
        rat_rows, all_metrics["rationales"] = [], {}
        for system, rows_df in llm_rows.items():
            rep = rationale_report(rows_df, df)
            all_metrics["rationales"][system] = rep
            invalid = int((rows_df.get("valid", pd.Series(["True"] * len(rows_df))).astype(str).str.lower() != "true").sum())
            hs = rep["human_scores"]
            rat_rows.append(
                [
                    system,
                    f"{invalid}/{len(rows_df)}",
                    _fmt_rate(rep["cites_retrieved_doc_rate"]),
                    _fmt_rate(rep["hallucinated_doc_id_rate"]),
                    _fmt_rate(rep["unsupported_date_rate"]),
                    _fmt_rate(rep["future_date_rate"]),
                    "not rated" if hs is None else f"{hs['mean']:.2f} (n={hs['n_rated']})",
                ]
            )
        print("\nRationale checks (TA Rule 6, separate from direction accuracy):")
        print(
            tabulate(
                rat_rows,
                headers=["System", "Invalid replies", "Cites retrieved doc", "Hallucinated doc_id",
                         "Unsupported date", "Future date", "Human score (0-2)"],
                tablefmt="github",
            )
        )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(all_metrics, fh, indent=2)
        print(f"Saved metrics to {args.out}")


if __name__ == "__main__":
    main()
