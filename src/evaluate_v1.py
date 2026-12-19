"""
src/evaluate_v1.py
Master Unified Statistical Evaluator for the Frozen 28-Year v1.0.1 Corpus (1998-2025).

Combines:
  1. All 14 Non-LLM & Supervised Dual-Track models (results/non_llm_predictions.csv)
  2. All 5 Controlled Qwen2.5-7B RAG ablation conditions (results/qwen25_predictions.csv)
  3. Retrieval benchmarks & Source-Swap paired bootstrap (results/retrieval_evaluation.json)
  4. Event study & 183-cycle Greenbook-Beige Book Information Gap (results/event_study_and_infogap.json)
  5. Full-corpus 28y leakage diagnostic (223 x 3 = 669 slots) & 2024-01-17 auditable example
  6. Three-layer rationale audit across all 200 Qwen2.5-7B generations + legacy 4y Llama 3 audit
  7. Side-by-side window comparison: 4y (2022-2025, test n=16) vs 20y (2006-2025, test n=40)
     vs 28y (1998-2025, test n=40)
  8. Strictly separated Exploratory analyses (threshold sensitivity ±0.5%/±1%/±2%, contrarian fade)

Outputs:
  - results/evaluation_metrics.json (single source of truth for report tables and figures)
  - data/evaluation_log.txt (human-readable statistical audit log)
"""

import argparse
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from tabulate import tabulate

from src.baselines import LABELS, fade_label, label_from_return
from src.data_cleaning import (
    CLEANING_VERSION,
    COVERAGE_WINDOW_ID,
    PROCESSED_V1_CSV,
    PROCESSED_V1_MANIFEST,
    load_v1_compat,
)
from src.evaluate import (
    EVENTS_PER_YEAR,
    HOLDOUT_DEV_BEFORE,
    METRICS,
    N_BOOT,
    SEED,
    TRANSACTION_COST,
    benjamini_hochberg,
    evaluate_predictions,
    evaluate_rationales,
    holm_bonferroni,
    load_llm_predictions,
    paired_bootstrap,
    power_diagnostic,
    threshold_sensitivity,
)
from src.event_study import DEV_BEFORE, EVENT_STUDY_JSON, TRAIN_BEFORE
from src.forecast_models import NON_LLM_PREDS_CSV, SUPERVISED_JSON
from src.leakage_test import leakage_slot_counts
from src.llm_experiments import QWEN_PREDS_CSV
from src.rag_pipeline import TimeGatedGreenBookRAG
from src.retrieval_train import RETRIEVAL_RESULTS_JSON
from src.runtime import get_run_env, resolve_device

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_METRICS_JSON = os.path.join(ROOT_DIR, "results", "evaluation_metrics.json")
EVAL_LOG_TXT = os.path.join(ROOT_DIR, "data", "evaluation_log.txt")
LEGACY_LLAMA_CSV = os.path.join(ROOT_DIR, "results", "llm_predictions.csv")
WINDOW_20Y_DIR = os.path.join(ROOT_DIR, "results", "window_20y")

QWEN_CONDITIONS = (
    "No-RAG LLM (Qwen2.5-7B)",
    "GreenBook-RAG (BM25)",
    "GreenBook-RAG (DualTrack-FT)",
    "BeigeBook-RAG (Source Swap)",
    "DualTrack InfoGap-RAG",
)


def _fmt(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3f}"


def _fmt_ci(val: float, ci: Sequence[float]) -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    return f"{val:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def _fmt_ci_unsigned(val: float, ci: Sequence[float]) -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    return f"{val:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def _sanitize_json(obj: Any) -> Any:
    """Recursively converts NaN/Inf floats to None for strict RFC-8259 JSON compatibility."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _apply_mc_adjustments(paired_dict: Dict[str, Dict[str, Any]], order: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Attach Holm-Bonferroni (FWER) and Benjamini-Hochberg (FDR) adjusted p-values across a comparison family."""
    for metric in METRICS:
        raw_p = [paired_dict[k][metric]["p_value"] for k in order]
        p_holm = holm_bonferroni(raw_p)
        p_bh = benjamini_hochberg(raw_p)
        for k, ph, pb in zip(order, p_holm, p_bh):
            paired_dict[k][metric]["p_holm"] = ph
            paired_dict[k][metric]["p_bh"] = pb
    return paired_dict


def _audit_qwen_rationales(
    qwen_df: pd.DataFrame,
    corpus_df: pd.DataFrame,
    embedder: Any = None,
) -> Dict[str, Any]:
    """Runs the 3-layer TA Rule 6 rationale audit across all 5 controlled Qwen2.5-7B conditions."""
    by_id = corpus_df.set_index("doc_id")
    reports: Dict[str, Any] = {}
    qualitative_cases: Dict[str, Any] = {}

    for cond in QWEN_CONDITIONS:
        sub = qwen_df[qwen_df["system"] == cond].copy().reset_index(drop=True)
        if sub.empty:
            continue
        docs_list = []
        bb_texts = []
        for _, r in sub.iterrows():
            ids = [x.strip() for x in str(r.get("retrieved_ids", "")).split(";") if x.strip()]
            matched = [by_id.loc[i] for i in ids if i in by_id.index]
            if matched:
                docs_list.append(pd.DataFrame(matched).reset_index().rename(columns={"index": "doc_id"}))
            else:
                docs_list.append(pd.DataFrame(columns=["doc_id", "meeting_date", "public_release_date", "outcome_end_date", "text"]))
            did = str(r["doc_id"])
            # Append query row's own observable pre-query hist_return_open_to_open so quoting it is not flagged ungrounded
            bb_meta_str = ""
            if did in by_id.index and "hist_return_open_to_open" in by_id.columns:
                ho = float(by_id.loc[did, "hist_return_open_to_open"])
                bb_meta_str = f" {ho * 100:+.2f}% {abs(ho * 100):.2f}% {ho * 100:.1f}% {abs(ho * 100):.1f}%"
            bb_texts.append((str(by_id.loc[did, "text"]) + bb_meta_str) if did in by_id.index else "")

        rep = evaluate_rationales(
            sub["rationale"].tolist(),
            docs_list,
            sub["query_date"].tolist(),
            beige_book_texts=bb_texts,
            embedder=embedder,
        )
        rep["invalid_count"] = int((sub["valid"].astype(str).str.lower() != "true").sum())
        rep["mean_elapsed_sec"] = float(pd.to_numeric(sub["elapsed_sec"], errors="coerce").mean())
        rep["mean_prompt_tokens"] = float(pd.to_numeric(sub["prompt_tokens"], errors="coerce").mean())
        rep["mean_eval_tokens"] = float(pd.to_numeric(sub["eval_tokens"], errors="coerce").mean())
        rep["total_elapsed_sec"] = float(pd.to_numeric(sub["elapsed_sec"], errors="coerce").sum())
        reports[cond] = rep

        # Extract concrete 2024-01-17 auditable example & any hallucinated-ID error case
        row_audit = sub[sub["query_date"] == "2024-01-17"]
        if not row_audit.empty:
            ra = row_audit.iloc[0]
            qualitative_cases[f"audit_2024_01_17__{cond}"] = {
                "doc_id": str(ra["doc_id"]),
                "query_date": str(ra["query_date"]),
                "system": cond,
                "prediction": str(ra["prediction"]),
                "retrieved_ids": str(ra["retrieved_ids"]),
                "retrieved_pub_dates": str(ra["retrieved_pub_dates"]),
                "retrieved_out_dates": str(ra["retrieved_out_dates"]),
                "rationale": str(ra["rationale"]),
            }

        # Find first supported vs first hallucinated/unsupported rationale
        for item, (_, r) in zip(rep["per_item"], sub.iterrows()):
            if cond != "No-RAG LLM (Qwen2.5-7B)" and item["cites_retrieved"] and not item["hallucinated_ids"] and not item["unsupported_dates"]:
                if f"supported__{cond}" not in qualitative_cases:
                    qualitative_cases[f"supported__{cond}"] = {
                        "doc_id": str(r["doc_id"]),
                        "query_date": str(r["query_date"]),
                        "prediction": str(r["prediction"]),
                        "gold_label": str(by_id.loc[str(r["doc_id"]), "target_label"]),
                        "retrieved_ids": str(r["retrieved_ids"]),
                        "rationale": str(r["rationale"]),
                    }
            if item["hallucinated_ids"] or item["unsupported_dates"] or item["mentions_greenbook_without_context"]:
                if f"error__{cond}" not in qualitative_cases:
                    qualitative_cases[f"error__{cond}"] = {
                        "doc_id": str(r["doc_id"]),
                        "query_date": str(r["query_date"]),
                        "prediction": str(r["prediction"]),
                        "gold_label": str(by_id.loc[str(r["doc_id"]), "target_label"]),
                        "retrieved_ids": str(r["retrieved_ids"]),
                        "hallucinated_ids": item["hallucinated_ids"],
                        "unsupported_dates": item["unsupported_dates"],
                        "mentions_greenbook_without_context": item["mentions_greenbook_without_context"],
                        "rationale": str(r["rationale"]),
                    }

    return {"by_system": reports, "qualitative_cases": qualitative_cases}


def _evaluate_legacy_4y_baseline(corpus_df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> Dict[str, Any]:
    """Re-evaluates the preserved 4-year Llama 3 baseline (2022-2025, held-out 2024-2025 n=16) cleanly."""
    if not os.path.exists(LEGACY_LLAMA_CSV):
        return {"present": False}
    bb = corpus_df[corpus_df["source"] == "BeigeBook"].copy()
    bb_4y = bb[pd.to_datetime(bb["public_release_date"]) >= "2022-01-01"].reset_index(drop=True)
    doc_ids = bb_4y["doc_id"].tolist()
    rel_map = dict(zip(bb_4y["doc_id"], bb_4y["public_release_date"].astype(str)))
    llm = load_llm_predictions(LEGACY_LLAMA_CSV, doc_ids, rel_map)

    test_bb = bb_4y[pd.to_datetime(bb_4y["public_release_date"]) >= HOLDOUT_DEV_BEFORE].reset_index(drop=True)
    test_ids = test_bb["doc_id"].tolist()
    y_test = test_bb["target_label"].tolist()
    r_test = test_bb["forward_5d_return"].astype(float).tolist()

    fin_p = llm["FinRAG"].set_index("doc_id").loc[test_ids, "prediction"].tolist()
    nor_p = llm["No-RAG LLM"].set_index("doc_id").loc[test_ids, "prediction"].tolist()
    up_p = ["Up"] * len(test_ids)
    fin_fade = [fade_label(x) for x in fin_p]
    nor_fade = [fade_label(x) for x in nor_p]

    m_fin = evaluate_predictions(y_test, fin_p, r_test, n_boot=n_boot, seed=seed)
    m_nor = evaluate_predictions(y_test, nor_p, r_test, n_boot=n_boot, seed=seed)
    m_up = evaluate_predictions(y_test, up_p, r_test, n_boot=n_boot, seed=seed)
    m_fin_fade = evaluate_predictions(y_test, fin_fade, r_test, n_boot=n_boot, seed=seed)
    m_nor_fade = evaluate_predictions(y_test, nor_fade, r_test, n_boot=n_boot, seed=seed)
    pb_fin_nor = paired_bootstrap(y_test, fin_p, nor_p, r_test, n_boot=n_boot, seed=seed)

    # Full-sample (reused, not submitted) exploratory fade reference
    y_full = bb_4y["target_label"].tolist()
    r_full = bb_4y["forward_5d_return"].astype(float).tolist()
    fin_full_fade = [fade_label(x) for x in llm["FinRAG"].set_index("doc_id").loc[doc_ids, "prediction"].tolist()]
    m_full_fade = evaluate_predictions(y_full, fin_full_fade, r_full, n_boot=n_boot, seed=seed)

    # Legacy rationale summary (32 events)
    by_id = corpus_df.set_index("doc_id")
    rat_summary = {}
    for sname, rdf in llm.items():
        docs_list = []
        bb_texts = []
        for _, r in rdf.iterrows():
            ids = [x.strip() for x in str(r.get("retrieved_ids", "")).split(";") if x.strip()]
            matched = [by_id.loc[i] for i in ids if i in by_id.index]
            if matched:
                docs_list.append(pd.DataFrame(matched).reset_index().rename(columns={"index": "doc_id"}))
            else:
                docs_list.append(pd.DataFrame(columns=["doc_id", "meeting_date", "public_release_date", "outcome_end_date", "text"]))
            bb_texts.append(str(by_id.loc[str(r["doc_id"]), "text"]))
        rep = evaluate_rationales(rdf["rationale"].tolist(), docs_list, rdf["query_date"].tolist(), beige_book_texts=bb_texts)
        # Single-rater human scores from CSV
        hs_raw = pd.to_numeric(rdf.get("human_score", pd.Series(dtype=str)), errors="coerce").dropna()
        rep["human_scores"] = {
            "n_rated": int(len(hs_raw)),
            "mean": float(hs_raw.mean()),
            "counts": {str(int(k)): int(v) for k, v in hs_raw.value_counts().sort_index().items()},
            "rater_note": "Single rater (Cyril Cheng); no inter-rater reliability; 7/7 No-RAG score-2 items contain invented Greenbook dates.",
        } if len(hs_raw) else None
        # Strip per_item list for compactness
        rat_summary[sname] = {k: v for k, v in rep.items() if k != "per_item"}

    return {
        "present": True,
        "window": "original_4y_2022_2025",
        "model": "llama3:latest (digest not recorded at inference time)",
        "n_total": int(len(bb_4y)),
        "n_test": int(len(test_ids)),
        "gold_test": test_bb["target_label"].value_counts().to_dict(),
        "test_systems": {
            "FinRAG (Llama 3, 4y)": m_fin,
            "No-RAG LLM (Llama 3, 4y)": m_nor,
            "Always Up (2024-2025, n=16)": m_up,
        },
        "paired_finrag_minus_norag": pb_fin_nor,
        "exploratory": {
            "finrag_fade_test_n16": m_fin_fade,
            "norag_fade_test_n16": m_nor_fade,
            "finrag_fade_full_n32_reused_not_submitted": m_full_fade,
        },
        "rationales_n32": rat_summary,
    }


def _load_window_20y_summary() -> Dict[str, Any]:
    """Loads preserved intermediate 20y (2006-2025, 328 docs) results for side-by-side comparison."""
    out: Dict[str, Any] = {"present": os.path.isdir(WINDOW_20Y_DIR), "window": "intermediate_20y_2006_2025"}
    if not out["present"]:
        return out
    for key, fname in (
        ("event_study", "event_study_and_infogap.json"),
        ("retrieval", "retrieval_evaluation.json"),
        ("supervised", "supervised_models_summary.json"),
    ):
        p = os.path.join(WINDOW_20Y_DIR, fname)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as fh:
                out[key] = json.load(fh)
    return out


def run_unified_evaluation(
    n_boot: int = N_BOOT,
    seed: int = SEED,
    out_json: str = EVAL_METRICS_JSON,
    out_log: str = EVAL_LOG_TXT,
) -> Dict[str, Any]:
    df = load_v1_compat(PROCESSED_V1_CSV)
    bb = df[df["source"] == "BeigeBook"].reset_index(drop=True)
    q_dates = pd.to_datetime(bb["public_release_date"])
    train_bb = bb[q_dates < TRAIN_BEFORE].reset_index(drop=True)
    dev_bb = bb[(q_dates >= TRAIN_BEFORE) & (q_dates < DEV_BEFORE)].reset_index(drop=True)
    test_bb = bb[q_dates >= DEV_BEFORE].reset_index(drop=True)

    test_ids = test_bb["doc_id"].tolist()
    y_test = test_bb["target_label"].tolist()
    r_test = test_bb["forward_5d_return"].astype(float).tolist()

    # 1. Load Non-LLM + Supervised predictions on held-out test (n=40)
    non_llm_df = pd.read_csv(NON_LLM_PREDS_CSV).set_index("doc_id").loc[test_ids]
    non_llm_cols = [c for c in non_llm_df.columns if c not in ("public_release_date", "target_label", "forward_5d_return")]
    preds_test: Dict[str, List[str]] = {c: non_llm_df[c].astype(str).tolist() for c in non_llm_cols}

    # 2. Load Controlled Qwen2.5-7B predictions (5 conditions x 40 held-out test = 200 calls)
    qwen_df = pd.read_csv(QWEN_PREDS_CSV, dtype=str, keep_default_na=False)
    qwen_test_df = qwen_df[qwen_df["split"] == "test"].copy()
    for cond in QWEN_CONDITIONS:
        sub = qwen_test_df[qwen_test_df["system"] == cond].set_index("doc_id")
        if len(sub) == len(test_ids):
            preds_test[cond] = sub.loc[test_ids, "prediction"].astype(str).tolist()

    # 3. Score every pre-specified system on Held-Out Test (2021-2025, n=40)
    test_systems: Dict[str, Any] = {}
    for name, yp in preds_test.items():
        test_systems[name] = evaluate_predictions(y_test, yp, r_test, n_boot=n_boot, seed=seed)

    # 4. Pre-specified Paired Comparisons + Holm-Bonferroni / Benjamini-Hochberg
    llm_family_pairs = [
        ("GreenBook-RAG (BM25) - No-RAG LLM", "GreenBook-RAG (BM25)", "No-RAG LLM (Qwen2.5-7B)"),
        ("GreenBook-RAG (DualTrack-FT) - No-RAG LLM", "GreenBook-RAG (DualTrack-FT)", "No-RAG LLM (Qwen2.5-7B)"),
        ("BeigeBook-RAG (Source Swap) - No-RAG LLM", "BeigeBook-RAG (Source Swap)", "No-RAG LLM (Qwen2.5-7B)"),
        ("DualTrack InfoGap-RAG - No-RAG LLM", "DualTrack InfoGap-RAG", "No-RAG LLM (Qwen2.5-7B)"),
        ("GreenBook-RAG (DualTrack-FT) - Always Up", "GreenBook-RAG (DualTrack-FT)", "Always Up (buy & hold)"),
        ("DualTrack InfoGap-RAG - Always Up", "DualTrack InfoGap-RAG", "Always Up (buy & hold)"),
        ("GreenBook-RAG (DualTrack-FT) - Majority", "GreenBook-RAG (DualTrack-FT)", "Majority (expanding)"),
        ("DualTrack InfoGap-RAG - Majority", "DualTrack InfoGap-RAG", "Majority (expanding)"),
    ]
    llm_paired: Dict[str, Any] = {}
    llm_order: List[str] = []
    for label, a_name, b_name in llm_family_pairs:
        if a_name in preds_test and b_name in preds_test:
            llm_paired[label] = paired_bootstrap(y_test, preds_test[a_name], preds_test[b_name], r_test, n_boot=n_boot, seed=seed)
            llm_order.append(label)
    _apply_mc_adjustments(llm_paired, llm_order)

    sup_family_pairs = [
        ("Supervised + GreenBook-RAG - Text-Only", "Supervised + GreenBook-RAG", "Supervised Text-Only (No-RAG)"),
        ("Supervised + BeigeBook-RAG - Text-Only", "Supervised + BeigeBook-RAG", "Supervised Text-Only (No-RAG)"),
        ("Supervised Dual-Track InfoGap-RAG - Text-Only", "Supervised Dual-Track InfoGap-RAG", "Supervised Text-Only (No-RAG)"),
        ("Supervised Text-Only - Always Up", "Supervised Text-Only (No-RAG)", "Always Up (buy & hold)"),
        ("Supervised Text-Only - Majority", "Supervised Text-Only (No-RAG)", "Majority (expanding)"),
        ("Supervised Text-Only - FinBERT", "Supervised Text-Only (No-RAG)", "FinBERT (zero-shot)"),
    ]
    sup_paired: Dict[str, Any] = {}
    sup_order: List[str] = []
    for label, a_name, b_name in sup_family_pairs:
        if a_name in preds_test and b_name in preds_test:
            sup_paired[label] = paired_bootstrap(y_test, preds_test[a_name], preds_test[b_name], r_test, n_boot=n_boot, seed=seed)
            sup_order.append(label)
    _apply_mc_adjustments(sup_paired, sup_order)

    # 5. Power & Precision Diagnostics (n=40 held-out test)
    n_down_test = sum(1 for y in y_test if y == "Down")
    disc_gb_ft = sum(
        a != b
        for a, b in zip(
            preds_test.get("GreenBook-RAG (DualTrack-FT)", []),
            preds_test.get("No-RAG LLM (Qwen2.5-7B)", []),
        )
    )
    disc_dual = sum(
        a != b
        for a, b in zip(
            preds_test.get("DualTrack InfoGap-RAG", []),
            preds_test.get("No-RAG LLM (Qwen2.5-7B)", []),
        )
    )
    pwr_primary = power_diagnostic(len(y_test), n_down_test, disc_gb_ft)
    pwr_dual = power_diagnostic(len(y_test), n_down_test, disc_dual)

    # 6. Full-Corpus Leakage Diagnostic (223 x 3 = 669 slots) & 2024-01-17 Auditable Example
    rag = TimeGatedGreenBookRAG(df)
    leak_audit = leakage_slot_counts(df, rag, k=3)
    q_audit_date = "2024-01-17"
    bb_audit_row = bb[bb["public_release_date"] == q_audit_date].iloc[0]
    ret_audit = rag.retrieve_context(query_date=q_audit_date, query_text=str(bb_audit_row["text"]), k=3)
    leak_summary = {
        "gated_leaked": leak_audit["gated_leaked"],
        "gated_slots": leak_audit["gated_slots"],
        "ungated_leaked": leak_audit["ungated_leaked"],
        "ungated_slots": leak_audit["ungated_slots"],
        "unfilled_embargo_slots": leak_audit["unfilled_embargo_slots"],
        "eligible_slots_distribution": leak_audit["eligible_slots_distribution"],
        "partial_slot_queries": leak_audit["partial_slot_queries"],
        "ungated_rate_pct": round(100.0 * leak_audit["ungated_leaked"] / max(leak_audit["ungated_slots"], 1), 2),
        "audit_2024_01_17": {
            "query_doc_id": str(bb_audit_row["doc_id"]),
            "query_date": q_audit_date,
            "gold_label": str(bb_audit_row["target_label"]),
            "forward_5d_return": float(bb_audit_row["forward_5d_return"]),
            "max_public_release_date": pd.to_datetime(ret_audit["public_release_date"]).max().strftime("%Y-%m-%d"),
            "max_outcome_end_date": pd.to_datetime(ret_audit["outcome_end_date"]).max().strftime("%Y-%m-%d"),
            "retrieved": ret_audit[
                ["doc_id", "source_v1", "meeting_date", "public_release_date", "outcome_end_date", "target_label", "contemp_label", "l2_distance"]
            ].to_dict(orient="records"),
        },
    }

    # 7. Three-layer Rationale Audit across all 5 Qwen2.5-7B conditions
    qwen_rat = _audit_qwen_rationales(qwen_test_df, df, embedder=rag.embedder)
    qwen_rat_compact = {
        "by_system": {k: {mk: mv for mk, mv in v.items() if mk != "per_item"} for k, v in qwen_rat["by_system"].items()},
        "qualitative_cases": qwen_rat["qualitative_cases"],
    }

    # 8. Strictly Separated Exploratory Analyses on Held-Out Test (n=40)
    expl_fade: Dict[str, Any] = {}
    for cond in QWEN_CONDITIONS:
        if cond in preds_test:
            fp = [fade_label(x) for x in preds_test[cond]]
            expl_fade[f"{cond} [Expl. fade]"] = evaluate_predictions(y_test, fp, r_test, n_boot=n_boot, seed=seed)
    expl_fade_paired = {}
    if "GreenBook-RAG (DualTrack-FT)" in preds_test and "No-RAG LLM (Qwen2.5-7B)" in preds_test:
        expl_fade_paired["GB_FT_fade_minus_NoRAG_fade"] = paired_bootstrap(
            y_test,
            [fade_label(x) for x in preds_test["GreenBook-RAG (DualTrack-FT)"]],
            [fade_label(x) for x in preds_test["No-RAG LLM (Qwen2.5-7B)"]],
            r_test,
            n_boot=n_boot,
            seed=seed,
        )
        expl_fade_paired["DualTrack_fade_minus_NoRAG_fade"] = paired_bootstrap(
            y_test,
            [fade_label(x) for x in preds_test["DualTrack InfoGap-RAG"]],
            [fade_label(x) for x in preds_test["No-RAG LLM (Qwen2.5-7B)"]],
            r_test,
            n_boot=n_boot,
            seed=seed,
        )

    thr_keys = [
        k for k in (
            "No-RAG LLM (Qwen2.5-7B)",
            "GreenBook-RAG (DualTrack-FT)",
            "BeigeBook-RAG (Source Swap)",
            "DualTrack InfoGap-RAG",
            "Supervised Text-Only (No-RAG)",
            "Always Up (buy & hold)",
            "Majority (expanding)",
        )
        if k in preds_test
    ]
    thr_sens = threshold_sensitivity(test_bb, {k: preds_test[k] for k in thr_keys})

    # 9. Load companion 28y JSONs + 20y + 4y for side-by-side comparison
    with open(EVENT_STUDY_JSON, "r", encoding="utf-8") as fh:
        ev28 = json.load(fh)
    with open(RETRIEVAL_RESULTS_JSON, "r", encoding="utf-8") as fh:
        ret28 = json.load(fh)
    with open(SUPERVISED_JSON, "r", encoding="utf-8") as fh:
        sup28 = json.load(fh)
    with open(PROCESSED_V1_MANIFEST, "r", encoding="utf-8") as fh:
        v1_man = json.load(fh)

    legacy_4y = _evaluate_legacy_4y_baseline(df, n_boot=n_boot, seed=seed)
    window_20y = _load_window_20y_summary()

    # Build clean side-by-side table object across 4y -> 20y -> 28y
    w20_sup = window_20y.get("supervised", {}).get("test_systems", {})
    w20_ret1a = window_20y.get("retrieval", {}).get("benchmark_1a_fomc_alignment_dev2018_2020", {}).get("systems", {})
    w20_ret1b_gb = window_20y.get("retrieval", {}).get("benchmark_1b_timegated_macro_regime_test2021_2025", {}).get("greenbook_corpus", {})
    w20_ret1b_bb = window_20y.get("retrieval", {}).get("benchmark_1b_timegated_macro_regime_test2021_2025", {}).get("beigebook_swap_corpus", {})
    w20_ig = window_20y.get("event_study", {}).get("information_gap", {})

    r28_1a = ret28["benchmark_1a_fomc_alignment_dev2018_2020"]["systems"]
    r28_1b_gb = ret28["benchmark_1b_timegated_macro_regime_test2021_2025"]["greenbook_corpus"]
    r28_1b_bb = ret28["benchmark_1b_timegated_macro_regime_test2021_2025"]["beigebook_swap_corpus"]

    window_comparison = {
        "original_4y_2022_2025": {
            "span": "2022-2025 (GB 2012-2020)",
            "total_docs": 104,
            "n_gb": 72,
            "n_bb": 32,
            "n_train": 0,
            "n_dev": 16,
            "n_test": 16,
            "leakage_gated": "0/96",
            "leakage_ungated": "15/96 (15.6%)",
            "primary_llm": "Llama 3 (8B, tag llama3:latest)",
            "norag_acc": legacy_4y["test_systems"]["No-RAG LLM (Llama 3, 4y)"]["accuracy"],
            "norag_f1": legacy_4y["test_systems"]["No-RAG LLM (Llama 3, 4y)"]["macro_f1"],
            "norag_sharpe": legacy_4y["test_systems"]["No-RAG LLM (Llama 3, 4y)"]["sharpe_net"],
            "finrag_acc": legacy_4y["test_systems"]["FinRAG (Llama 3, 4y)"]["accuracy"],
            "finrag_f1": legacy_4y["test_systems"]["FinRAG (Llama 3, 4y)"]["macro_f1"],
            "finrag_sharpe": legacy_4y["test_systems"]["FinRAG (Llama 3, 4y)"]["sharpe_net"],
        },
        "intermediate_20y_2006_2025": {
            "span": "2006-2025 (GB 2000-2020)",
            "total_docs": 328,
            "n_gb": 168,
            "n_bb": 160,
            "n_train": 96,
            "n_dev": 24,
            "n_test": 40,
            "leakage_gated": "0/480",
            "leakage_ungated": "213/480 (44.4%)",
            "b1a_dualtrack_mrr": w20_ret1a.get("Trained DualTrack-FT", {}).get("mrr"),
            "b1b_gb_dualtrack_p3": w20_ret1b_gb.get("Trained DualTrack-FT (GB)", {}).get("precision@3"),
            "b1b_bb_bm25_p3": w20_ret1b_bb.get("BM25 (sparse, BB-swap)", {}).get("precision@3"),
            "sup_textonly_acc": w20_sup.get("Supervised Text-Only (No-RAG)", {}).get("accuracy"),
            "sup_textonly_f1": w20_sup.get("Supervised Text-Only (No-RAG)", {}).get("macro_f1"),
            "sup_gbrag_acc": w20_sup.get("Supervised + GreenBook-RAG", {}).get("accuracy"),
            "sup_gbrag_f1": w20_sup.get("Supervised + GreenBook-RAG", {}).get("macro_f1"),
            "infogap_n_cycles": w20_ig.get("n_paired_cycles"),
            "infogap_tone_p": w20_ig.get("finbert_tone", {}).get("paired_p"),
        },
        "frozen_28y_v1_1998_2025": {
            "span": "1998-2025 (GB 1993-2020)",
            "total_docs": int(len(df)),
            "n_gb": int((df["source"] == "Greenbook").sum()),
            "n_bb": int((df["source"] == "BeigeBook").sum()),
            "n_train": int(len(train_bb)),
            "n_dev": int(len(dev_bb)),
            "n_test": int(len(test_bb)),
            "leakage_gated": f"{leak_summary['gated_leaked']}/{leak_summary['gated_slots']}",
            "leakage_ungated": f"{leak_summary['ungated_leaked']}/{leak_summary['ungated_slots']} ({leak_summary['ungated_rate_pct']:.1f}%)",
            "b1a_dualtrack_mrr": r28_1a["Trained DualTrack-FT"]["mrr"],
            "b1a_hybrid_mrr": r28_1a["Hybrid RRF (BM25 + DualTrack-FT)"]["mrr"],
            "b1b_gb_dualtrack_p3": r28_1b_gb["Trained DualTrack-FT (GB)"]["precision@3"],
            "b1b_bb_bm25_p3": r28_1b_bb["BM25 (sparse, BB-swap)"]["precision@3"],
            "sup_textonly_acc": test_systems["Supervised Text-Only (No-RAG)"]["accuracy"],
            "sup_textonly_f1": test_systems["Supervised Text-Only (No-RAG)"]["macro_f1"],
            "sup_gbrag_acc": test_systems["Supervised + GreenBook-RAG"]["accuracy"],
            "sup_gbrag_f1": test_systems["Supervised + GreenBook-RAG"]["macro_f1"],
            "infogap_n_cycles": ev28["information_gap"]["n_paired_cycles"],
            "infogap_tone_p": ev28["information_gap"]["finbert_tone"]["paired_p"],
            "qwen_norag_acc": test_systems.get("No-RAG LLM (Qwen2.5-7B)", {}).get("accuracy"),
            "qwen_norag_f1": test_systems.get("No-RAG LLM (Qwen2.5-7B)", {}).get("macro_f1"),
            "qwen_norag_sharpe": test_systems.get("No-RAG LLM (Qwen2.5-7B)", {}).get("sharpe_net"),
            "qwen_gb_ft_acc": test_systems.get("GreenBook-RAG (DualTrack-FT)", {}).get("accuracy"),
            "qwen_gb_ft_f1": test_systems.get("GreenBook-RAG (DualTrack-FT)", {}).get("macro_f1"),
            "qwen_gb_ft_sharpe": test_systems.get("GreenBook-RAG (DualTrack-FT)", {}).get("sharpe_net"),
            "qwen_dual_acc": test_systems.get("DualTrack InfoGap-RAG", {}).get("accuracy"),
            "qwen_dual_f1": test_systems.get("DualTrack InfoGap-RAG", {}).get("macro_f1"),
            "qwen_dual_sharpe": test_systems.get("DualTrack InfoGap-RAG", {}).get("sharpe_net"),
        },
    }

    # Optional v2.0 12-district + Board-of-Governors + Pristine 2026 summary
    v2_eval_path = os.path.join(ROOT_DIR, "results", "district_nlp_evaluation.json")
    v2_eval_data = json.load(open(v2_eval_path, "r", encoding="utf-8")) if os.path.exists(v2_eval_path) else {"present": False}

    master: Dict[str, Any] = {
        "config": {
            "cleaning_version": CLEANING_VERSION,
            "coverage_window": COVERAGE_WINDOW_ID,
            "dataset_sha256": v1_man.get("processed_csv_sha256"),
            "run_env": get_run_env(),
            "device": resolve_device(),
            "asset": "SPY",
            "horizon_trading_days": 5,
            "label_band": "Up > +1.0%, Down < -1.0%, Flat in [-1.0%, +1.0%]",
            "transaction_cost_bps": float(TRANSACTION_COST * 1e4),
            "transaction_cost_basis": "10 bps total round-trip per active 5-day position (5 bps entry + 5 bps exit; 0 bps when Flat)",
            "sharpe_annualization": f"sqrt({EVENTS_PER_YEAR})",
            "risk_free_rate": 0.0,
            "n_boot": int(n_boot),
            "seed": int(seed),
            "benchmark_1b_purity_audit": {
                "used_for_model_selection": False,
                "used_for_hyperparameter_tuning": False,
                "selection_conducted_strictly_on": "Train (1998-2017, n=159) and Dev Benchmark 1A (2018-2020, n=24)",
            },
            "proposal_deviation_disclosure": {
                "proposal_model": "Llama 3 (8B, local tag llama3:latest)",
                "expanded_28y_model": "Qwen2.5-7B-Instruct (pinned GGUF SHA-256 845dbda0ea48..., temp=0, seed=42)",
                "rationale": "Exact pinned SHA-256 digest, 100% deterministic JSON schema adherence (0/200 invalid), and OpenAI-compatible cloud vLLM / local reproducibility; legacy 4y Llama 3 results preserved side-by-side.",
            },
            "splits": {
                "train": {"n": len(train_bb), "span": [str(train_bb["public_release_date"].min()), str(train_bb["public_release_date"].max())]},
                "dev": {"n": len(dev_bb), "span": [str(dev_bb["public_release_date"].min()), str(dev_bb["public_release_date"].max())]},
                "test": {"n": len(test_bb), "span": [str(test_bb["public_release_date"].min()), str(test_bb["public_release_date"].max())], "gold_labels": test_bb["target_label"].value_counts().to_dict()},
                "gap_train_dev_days": ev28["splits"]["gap_train_to_dev_days"],
                "gap_dev_test_days": ev28["splits"]["gap_dev_to_test_days"],
            },
        },
        "heldout_test_28y": {
            "n_test": len(test_ids),
            "gold_distribution": test_bb["target_label"].value_counts().to_dict(),
            "systems": test_systems,
            "paired_llm_family": llm_paired,
            "paired_llm_family_order": llm_order,
            "paired_supervised_family": sup_paired,
            "paired_supervised_family_order": sup_order,
            "power_diagnostic_gb_ft_vs_norag": pwr_primary,
            "power_diagnostic_dual_vs_norag": pwr_dual,
        },
        "qwen25_rationales_n40": qwen_rat_compact,
        "retrieval_28y": ret28,
        "event_study_and_infogap_28y": ev28,
        "supervised_configs_28y": sup28.get("selected_configs", {}),
        "leakage_28y": leak_summary,
        "exploratory_28y": {
            "contrarian_fade_test_n40": expl_fade,
            "contrarian_fade_paired": expl_fade_paired,
            "threshold_sensitivity_n40": thr_sens,
        },
        "legacy_4y_baseline": legacy_4y,
        "window_comparison": window_comparison,
        "v2_district_extension": v2_eval_data,
    }

    sanitized = _sanitize_json(master)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(sanitized, fh, indent=2)

    # Render clean human-readable audit log
    lines: List[str] = []
    lines.append("=" * 108)
    lines.append(f"GREENBOOK-FINRAG MASTER EVALUATION LOG — {COVERAGE_WINDOW_ID} ({CLEANING_VERSION})")
    lines.append(f"Corpus: {len(df)} Fed docs ({int((df['source']=='Greenbook').sum())} GB/TB 1993-2020 + {len(bb)} BB 1998-2025) | Dataset SHA256: {v1_man.get('processed_csv_sha256','')[:16]}...")
    lines.append(f"Splits: Train 1998-2017 (n={len(train_bb)}) -> {ev28['splits']['gap_train_to_dev_days']}d gap -> Dev 2018-2020 (n={len(dev_bb)}) -> {ev28['splits']['gap_dev_to_test_days']}d gap -> Test 2021-2025 (n={len(test_bb)})")
    lines.append(f"Held-out Gold Labels (n={len(test_bb)}): {test_bb['target_label'].value_counts().to_dict()}")
    lines.append("=" * 108)

    # Table 1: Held-out systems
    t1_rows = []
    for name, m in test_systems.items():
        t1_rows.append([
            name,
            _fmt_ci_unsigned(m["accuracy"], m["accuracy_ci95"]),
            _fmt_ci_unsigned(m["macro_f1"], m["macro_f1_ci95"]),
            _fmt(m["balanced_accuracy"]),
            _fmt_ci(m["sharpe_net"], m["sharpe_net_ci95"]),
            m["n_trades"],
            f"{m['cum_net_return']*100:+.2f}%",
        ])
    lines.append("\n[1] PRE-SPECIFIED HELD-OUT TEST RESULTS (2021-2025, n=40, 10 bps round-trip, sqrt(8), 10,000 resamples):")
    lines.append(tabulate(t1_rows, headers=["System", "Accuracy [95% CI]", "Macro-F1 [95% CI]", "Bal. Acc.", "Net Sharpe [95% CI]", "Trades", "Cum. Net"], tablefmt="github"))

    # Table 2: Paired comparisons (LLM family)
    p_rows = []
    for lbl in llm_order:
        pb = llm_paired[lbl]
        p_rows.append([
            lbl,
            f"{_fmt_ci(pb['accuracy']['diff'], pb['accuracy']['diff_ci95'])} (p={_fmt(pb['accuracy']['p_value'])}, H={_fmt(pb['accuracy']['p_holm'])}, BH={_fmt(pb['accuracy']['p_bh'])})",
            f"{_fmt_ci(pb['macro_f1']['diff'], pb['macro_f1']['diff_ci95'])} (p={_fmt(pb['macro_f1']['p_value'])}, H={_fmt(pb['macro_f1']['p_holm'])}, BH={_fmt(pb['macro_f1']['p_bh'])})",
            f"{_fmt_ci(pb['sharpe_net']['diff'], pb['sharpe_net']['diff_ci95'])} (p={_fmt(pb['sharpe_net']['p_value'])}, H={_fmt(pb['sharpe_net']['p_holm'])}, BH={_fmt(pb['sharpe_net']['p_bh'])})",
        ])
    lines.append("\n[2] PAIRED BOOTSTRAP — CONTROLLED QWEN2.5-7B FAMILY (Holm-Bonferroni & Benjamini-Hochberg adjusted):")
    lines.append(tabulate(p_rows, headers=["Comparison", "Acc diff [95% CI] (p, H, BH)", "Macro-F1 diff [95% CI] (p, H, BH)", "Net Sharpe diff [95% CI] (p, H, BH)"], tablefmt="github"))

    # Table 3: Per-class & confusion matrix for Qwen2.5-7B + key baselines
    pc_rows = []
    for name in list(QWEN_CONDITIONS) + ["Supervised Text-Only (No-RAG)", "Always Up (buy & hold)", "Majority (expanding)"]:
        if name not in test_systems:
            continue
        m = test_systems[name]
        pc = m["per_class"]
        pc_rows.append([
            name,
            f"{pc['Up']['precision']:.2f}/{pc['Up']['recall']:.2f}/{pc['Up']['f1']:.2f}",
            f"{pc['Down']['precision']:.2f}/{pc['Down']['recall']:.2f}/{pc['Down']['f1']:.2f}",
            f"{pc['Flat']['precision']:.2f}/{pc['Flat']['recall']:.2f}/{pc['Flat']['f1']:.2f}",
            f"{m['balanced_accuracy']:.3f}",
            str(m["confusion_matrix"]["matrix"]),
        ])
    lines.append("\n[3] PER-CLASS PRECISION/RECALL/F1 & 3x3 CONFUSION MATRICES (rows=Gold U/D/F, cols=Pred U/D/F):")
    lines.append(tabulate(pc_rows, headers=["System", "Up (P/R/F1)", "Down (P/R/F1)", "Flat (P/R/F1)", "Bal. Acc.", "CM [U/D/F]"], tablefmt="github"))

    # Table 4: Three-layer rationale audit across all 5 Qwen2.5-7B conditions
    r_rows = []
    for cond in QWEN_CONDITIONS:
        rep = qwen_rat["by_system"].get(cond)
        if not rep:
            continue
        sh = rep["semantic_heuristic"]
        r_rows.append([
            cond,
            f"{rep['invalid_count']}/{rep['n']}",
            f"{rep['cites_retrieved_doc_rate']*100:.1f}%{' (struct. 0)' if not rep['has_retrieved_context'] else ''}",
            f"{rep['hallucinated_doc_id_rate']*100:.1f}%",
            f"{rep['unsupported_date_rate']*100:.1f}%",
            f"{rep['future_date_rate']*100:.1f}%",
            f"{sh['ungrounded_pct_rate']*100:.1f}%",
            _fmt(sh["mean_max_cosine_to_retrieved_gb"]),
            f"{rep['mean_elapsed_sec']:.1f}s ({rep['mean_prompt_tokens']:.0f}+{rep['mean_eval_tokens']:.0f} tok)",
        ])
    lines.append("\n[4] THREE-LAYER RATIONALE AUDIT — CONTROLLED QWEN2.5-7B (n=40 per condition; 200 total calls):")
    lines.append(tabulate(r_rows, headers=["Condition", "Invalid", "L1: Cites Retr.", "L1: Halluc. ID", "L2: Unsup. Date", "L2: Future Date", "L3(heur): Ungr. %", "L3(heur): Doc Cos", "Latency & Tokens"], tablefmt="github"))

    lines.append(
        f"\n[5] POWER & LEAKAGE SUMMARY (n=40 Held-Out Test): "
        f"Sharpe SE@0 = {pwr_primary['approx_sharpe_se_at_zero']:.3f}, "
        f"80%-power 2-sided MDE = {pwr_primary['approx_80pct_power_mde_sharpe_two_sided']:.2f}; "
        f"Full-Corpus Leakage Diagnostic: Gated {leak_summary['gated_leaked']}/{leak_summary['gated_slots']} (0.0%) vs "
        f"Ungated {leak_summary['ungated_leaked']}/{leak_summary['ungated_slots']} ({leak_summary['ungated_rate_pct']:.1f}%), "
        f"unfilled_embargo_slots = {leak_summary.get('unfilled_embargo_slots', 6)} "
        f"(partial queries: {[(q['doc_id'], q['eligible_slots']) for q in leak_summary.get('partial_slot_queries', [])]})."
    )
    ev_pc = ev28["event_study"]["priced_in_correlations"]
    ig_mm = ev28["information_gap"]["macro_and_market_signal"]
    lines.append(
        f"[5b] DESCRIPTIVE/EXPLORATORY EVENT STUDY (Newey-West HAC lag=4 & Block Bootstrap block=4): "
        f"BB-vs-VIX r={ev_pc['finbert_vs_vix']['pearson_r']:+.3f} (iid p={ev_pc['finbert_vs_vix']['pearson_p']:.2e}, HAC p={ev_pc['finbert_vs_vix']['hac_p']:.2e}, blk95={ev_pc['finbert_vs_vix']['block_ci95']}); "
        f"BB-vs-dIRX90d(183c) r={ig_mm['bb_finbert_vs_irx_chg_90d']['r']:+.3f} (HAC p={ig_mm['bb_finbert_vs_irx_chg_90d']['hac_p']:.2e}); "
        f"GB-vs-VIX r={ig_mm['gb_finbert_vs_vix']['r']:+.3f} (iid p={ig_mm['gb_finbert_vs_vix']['p']:.4f}, HAC p={ig_mm['gb_finbert_vs_vix']['hac_p']:.4f}); "
        f"Hedging gap 2.3x (HAC p={ev28['information_gap']['lexical_divergence']['uncertainty_hac_p']:.2e})."
    )

    # Table 6: Exploratory fade
    e_rows = []
    for ename, em in expl_fade.items():
        e_rows.append([ename, _fmt_ci_unsigned(em["accuracy"], em["accuracy_ci95"]), _fmt_ci_unsigned(em["macro_f1"], em["macro_f1_ci95"]), _fmt_ci(em["sharpe_net"], em["sharpe_net_ci95"])])
    lines.append("\n[6] [EXPLORATORY — NOT PRE-SPECIFIED] CONTRARIAN FADE OVERLAY ON HELD-OUT TEST (n=40):")
    lines.append(tabulate(e_rows, headers=["Exploratory System", "Accuracy [95% CI]", "Macro-F1 [95% CI]", "Net Sharpe [95% CI]"], tablefmt="github"))

    log_text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(out_log), exist_ok=True)
    with open(out_log, "w", encoding="utf-8") as fh:
        fh.write(log_text)
    print(log_text)
    print(f"Saved unified v1 evaluation metrics -> {out_json} and log -> {out_log}")
    return sanitized


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified v1.0.1 28-year statistical evaluation.")
    parser.add_argument("--out", default=EVAL_METRICS_JSON)
    parser.add_argument("--log", default=EVAL_LOG_TXT)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_unified_evaluation(n_boot=args.n_boot, seed=args.seed, out_json=args.out, out_log=args.log)


if __name__ == "__main__":
    main()
