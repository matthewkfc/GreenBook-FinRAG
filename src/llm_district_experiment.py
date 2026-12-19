"""
src/llm_district_experiment.py
Controlled Qwen2.5-7B Multi-Document District + Board-of-Governors + Time-Gated Analog RAG
on Second-Stage Held-Out Test (2021-2025, n=40) AND Pristine Forward Holdout (2026, n=8).

Also runs controlled No-RAG LLM (Qwen2.5-7B) on pristine 2026 (n=8) using the exact v1 prompt
for an apples-to-apples pristine 2026 comparison (total 56 controlled LLM calls).

Strict Scientific Integrity:
  - Identical model (`qwen2.5:7b`, pinned GGUF digest `845dbda0...`), temperature=0, seed=42.
  - Every retrieved historical Beige Book analog satisfies:
      public_release_date < query_date AND outcome_end < query_date.
  - Every retrieved FOMC Statement & FOMC Minutes satisfies:
      public_release_date < query_date (and Minutes release lag >= 14 days).
  - Resumable CSV persistence at results/qwen25_district_predictions.csv.
"""

import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data_cleaning import CLEANING_VERSION, COVERAGE_WINDOW_ID, INTERIM_DIR, PROCESSED_V1_CSV
from src.district_and_fomc_ingest import (
    BB_2026_CSV,
    CORE_FIN_TECH_DISTRICTS,
    DISTRICT_NAMES,
    DISTRICT_SCORES_CSV,
    DISTRICTS,
    FOMC_DOCS_CSV,
    FOMC_SCORES_CSV,
)
from src.district_nlp_models import V2_FEATURES_CSV
from src.event_study import DEV_BEFORE
from src.llm_experiments import CONTROLLED_PROMPT, OUTPUT_COLS, QWEN_MODEL, _call_qwen
from src.runtime import get_run_env

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QWEN_V2_PREDS_CSV = os.path.join(ROOT_DIR, "results", "qwen25_district_predictions.csv")

DISTRICT_BOG_PROMPT = """You are a quantitative macroeconomist evaluating multi-document Federal Reserve communications for 5-trading-day equity direction.

### TASK
Analyze the 12-District Federal Reserve Beige Book breakdown, the latest strictly prior Board of Governors policy communications, and the top-3 time-gated historical regional analogs below to predict the 5-trading-day forward direction of SPY (entry at first trading open strictly after {query_date}, exit five trading days later).

### LABEL DEFINITIONS (5-Trading-Day Forward SPY Return, T+1 Open to T+6 Open)
- "Up": return strictly greater than +1.0%
- "Down": return strictly less than -1.0%
- "Flat": return between -1.0% and +1.0% inclusive

Note the historical equity risk premium and transaction cost: use "Up" when regional breadth/financial centers and historical analogs support positive equity drift, "Down" when multi-district deterioration, credit stress, or hawkish policy divergence indicate clear downside risk, and "Flat" when signals conflict or historical analogs are predominantly range-bound.

### OBSERVABLE PRE-QUERY MACRO CONTEXT (KNOWN ON OR BEFORE {query_date})
- Monetary Policy Regime (trailing 90d T-bill change): {policy_regime} (90d yield change: {irx_chg:+.2f} pp)
- Pre-release VIX: {vix_level:.1f} | Prior 5d open-to-open SPY return: {hist_o2o:+.2%}

### 12-DISTRICT BEIGE BOOK SCORECARD ({doc_id}, RELEASE DATE: {query_date})
{district_scorecard}

### LATEST STRICTLY TIME-GATED BOARD OF GOVERNORS COMMUNICATIONS (PUBLISHED < {query_date})
{bog_block}

### TOP-3 TIME-GATED HISTORICAL 12-DISTRICT ANALOGS (PUBLISHED & OUTCOMES CLOSED < {query_date})
{analog_block}

### CURRENT NATIONAL SUMMARY EXCERPT ({doc_id})
{beige_book_text}

### OUTPUT REQUIREMENTS
Respond with ONLY a valid JSON object matching this exact schema (no markdown fences, no extra keys):
{{
  "prediction": "Up" | "Down" | "Flat",
  "rationale": "Concise 2-4 sentence macroeconomic justification explicitly citing at least one retrieved doc_id verbatim from the Board of Governors or historical analog sections above (plus key Federal Reserve district shifts). Do NOT invent doc_ids or dates not present above."
}}
"""


def _format_district_scorecard(feat_row: pd.Series) -> str:
    # Sort 12 districts by delta and by tone
    d_rows = []
    for d in DISTRICTS:
        d_rows.append((
            d,
            DISTRICT_NAMES[d],
            "Core" if d in CORE_FIN_TECH_DISTRICTS else "Periph",
            float(feat_row[f"d_{d}_net"]),
            float(feat_row[f"d_{d}_delta"]),
            float(feat_row[f"d_{d}_cred"]) * 100.0,
        ))
    by_tone = sorted(d_rows, key=lambda x: x[3], reverse=True)
    top3 = ", ".join(f"{x[1]}({x[3]:+.2f}, d={x[4]:+.2f})" for x in by_tone[:3])
    bot3 = ", ".join(f"{x[1]}({x[3]:+.2f}, d={x[4]:+.2f})" for x in by_tone[-3:])
    core_detail = ", ".join(
        f"{DISTRICT_NAMES[d]}={float(feat_row[f'd_{d}_net']):+.2f}(d={float(feat_row[f'd_{d}_delta']):+.2f})"
        for d in CORE_FIN_TECH_DISTRICTS
    )
    return (
        f"- National Summary FinBERT Tone: {float(feat_row['nat_finbert_net']):+.3f} (change vs prior: {float(feat_row['nat_finbert_delta']):+.3f})\n"
        f"- 12-District Mean Tone: {float(feat_row['dist_mean_net']):+.3f} | Cross-District Std (Dispersion): {float(feat_row['dist_std_net']):.3f}\n"
        f"- Financial/Tech/Industrial Core (NY/SF/CH/BO/DA): {float(feat_row['core_net']):+.3f} (change: {float(feat_row['core_delta']):+.3f}) "
        f"vs Peripheral (7 districts): {float(feat_row['periph_net']):+.3f} | Core-minus-NatSum Surprise: {float(feat_row['core_minus_natsum']):+.3f}\n"
        f"- Diffusion Breadth: {float(feat_row['breadth_pos'])*100:.0f}% positive tone | {float(feat_row['breadth_improving'])*100:.0f}% improving vs prior release\n"
        f"- District Credit Stress Rate: mean {float(feat_row['dist_cred_mean'])*100:.2f}%, max {float(feat_row['dist_cred_max'])*100:.2f}% | "
        f"Core Cities: {core_detail}\n"
        f"- Strongest Districts: {top3}\n"
        f"- Weakest Districts: {bot3}"
    )


def _select_top_analogs_and_bog(
    idx: int,
    panel: pd.DataFrame,
    fomc_sc: pd.DataFrame,
    fomc_txt: Dict[str, str],
    bb_txt: Dict[str, str],
    state_cols: List[str],
    X_state: np.ndarray,
) -> Tuple[str, str, List[str], List[str], List[str], List[str]]:
    """Strictly time-gated selection of latest FOMC Statement + Minutes and top-3 12-district historical analogs."""
    qdt = panel.loc[idx, "pub_dt"]
    qdate_str = str(panel.loc[idx, "public_release_date"])

    retrieved_ids: List[str] = []
    retrieved_labels: List[str] = []
    retrieved_pubs: List[str] = []
    retrieved_outs: List[str] = []

    # 1. Board of Governors (strictly pub_dt < qdt)
    bog_lines: List[str] = []
    for dtype, nice_name in [("fomc_statement", "FOMC Policy Statement"), ("fomc_minutes", "FOMC Minutes")]:
        elig = fomc_sc[(fomc_sc["doc_type"] == dtype) & (fomc_sc["pub_dt"] < qdt)]
        if not elig.empty:
            r = elig.iloc[-1]
            assert r["pub_dt"] < qdt
            did = str(r["doc_id"])
            exc = str(fomc_txt.get(did, ""))[:520].rsplit(" ", 1)[0]
            bog_lines.append(
                f"- doc_id: {did} ({nice_name}) | meeting_date: {r['meeting_date']} | "
                f"public_release_date: {r['public_release_date']} | FinBERT={float(r['finbert_net']):+.3f} | "
                f"Hawk={float(r['hawk_rate'])*100:.2f}%, Dove={float(r['dove_rate'])*100:.2f}%\n"
                f"  Excerpt: {exc}"
            )
            retrieved_ids.append(did)
            retrieved_labels.append(dtype)
            retrieved_pubs.append(str(r["public_release_date"]))
            retrieved_outs.append(str(r["public_release_date"]))
    bog_block = "\n".join(bog_lines) if bog_lines else "None available prior to query date."

    # 2. Top-3 12-District State-Vector Historical Analogs (strictly pub_dt < qdt AND out_end_dt < qdt)
    elig_idx = np.where((panel["pub_dt"] < qdt) & (panel["out_end_dt"] < qdt))[0]
    H = X_state[elig_idx]
    mu = np.nanmean(H, axis=0)
    sd = np.nanstd(H, axis=0) + 1e-6
    H_z = np.nan_to_num((H - mu) / sd, nan=0.0)
    q_z = np.nan_to_num((X_state[idx] - mu) / sd, nan=0.0)
    sims = (H_z @ q_z) / ((np.linalg.norm(H_z, axis=1) + 1e-8) * (np.linalg.norm(q_z) + 1e-8))
    top_local = np.argsort(sims)[::-1][:3]
    top_global = elig_idx[top_local]

    analog_lines: List[str] = []
    for rank, (gl_i, sim_v) in enumerate(zip(top_global, sims[top_local]), start=1):
        ar = panel.loc[gl_i]
        assert ar["pub_dt"] < qdt and ar["out_end_dt"] < qdt
        did = str(ar["doc_id"])
        exc = str(bb_txt.get(did, ""))[:520].rsplit(" ", 1)[0]
        analog_lines.append(
            f"[{rank}] doc_id: {did} (12-District Analog, cos_sim={float(sim_v):.3f}) | "
            f"public_release_date: {ar['public_release_date']} | outcome_end_date: {ar['outcome_end']} | "
            f"policy_regime: {ar['policy_regime']} | CoreTone={float(ar['core_net']):+.2f}, BreadthImp={float(ar['breadth_improving'])*100:.0f}% | "
            f"realized_5d_SPY_Outcome: {ar['label']} ({float(ar['forward_return'])*100:+.2f}%)\n"
            f"  Excerpt: {exc}"
        )
        retrieved_ids.append(did)
        retrieved_labels.append(str(ar["label"]))
        retrieved_pubs.append(str(ar["public_release_date"]))
        retrieved_outs.append(str(ar["outcome_end"]))

    analog_block = "\n\n".join(analog_lines)
    return bog_block, analog_block, retrieved_ids, retrieved_labels, retrieved_pubs, retrieved_outs


def run_llm_district_experiment() -> pd.DataFrame:
    panel = pd.read_csv(V2_FEATURES_CSV)
    panel["pub_dt"] = pd.to_datetime(panel["public_release_date"])
    panel["out_end_dt"] = pd.to_datetime(panel["outcome_end"])

    v1_df = pd.read_csv(PROCESSED_V1_CSV, keep_default_na=False)
    bb_26 = pd.read_csv(BB_2026_CSV, keep_default_na=False)
    bb_txt = dict(zip(v1_df["doc_id"], v1_df["text"]))
    bb_txt.update(dict(zip(bb_26["doc_id"], bb_26["text"])))

    fomc_sc = pd.read_csv(FOMC_SCORES_CSV)
    fomc_sc["pub_dt"] = pd.to_datetime(fomc_sc["public_release_date"])
    fomc_docs = pd.read_csv(FOMC_DOCS_CSV, keep_default_na=False)
    fomc_txt = dict(zip(fomc_docs["doc_id"], fomc_docs["text"]))

    state_cols = [f"d_{d}_net" for d in DISTRICTS] + [f"d_{d}_delta" for d in DISTRICTS] + [
        "dist_std_net", "breadth_improving", "dist_cred_mean", "vix_level", "irx_chg_90d", "hist_return_open_to_open"
    ]
    X_state = panel[state_cols].values.astype(float)

    # Load existing results for resumability
    existing_keys = set()
    rows: List[Dict[str, Any]] = []
    if os.path.exists(QWEN_V2_PREDS_CSV):
        ex_df = pd.read_csv(QWEN_V2_PREDS_CSV, keep_default_na=False)
        rows = ex_df.to_dict(orient="records")
        for r in rows:
            existing_keys.add((str(r["doc_id"]), str(r["system"])))

    # Jobs:
    # 1) District-BoG-RAG on 2021-2025 (n=40) + Pristine 2026 (n=8) = 48 calls
    # 2) No-RAG LLM (Qwen2.5-7B) on Pristine 2026 (n=8) = 8 calls (2021-2025 already in qwen25_predictions.csv)
    target_indices = np.where(panel["pub_dt"] >= pd.Timestamp(DEV_BEFORE))[0]
    jobs: List[Tuple[int, str]] = []
    for idx in target_indices:
        did = str(panel.loc[idx, "doc_id"])
        qdt = panel.loc[idx, "pub_dt"]
        jobs.append((idx, "District-BoG-RAG (Qwen2.5-7B)"))
        if qdt >= pd.Timestamp("2026-01-01"):
            jobs.append((idx, "No-RAG LLM (Qwen2.5-7B)"))

    todo = [(i, s) for i, s in jobs if (str(panel.loc[i, "doc_id"]), s) not in existing_keys]
    print(f"[LLM v2.0] Total scheduled={len(jobs)} | Cached={len(jobs)-len(todo)} | Running={len(todo)} (RUN_ENV={get_run_env()})")

    t_start = time.time()
    for step, (idx, sys_name) in enumerate(todo, start=1):
        row = panel.loc[idx]
        did = str(row["doc_id"])
        qdate = str(row["public_release_date"])
        sp_lbl = "pristine_2026" if row["pub_dt"] >= pd.Timestamp("2026-01-01") else "test_2021_2025"
        text_exc = str(bb_txt.get(did, ""))[:2200]

        if sys_name == "No-RAG LLM (Qwen2.5-7B)":
            prompt = CONTROLLED_PROMPT.format(
                query_date=qdate,
                policy_regime=row["policy_regime"],
                irx_chg=float(row["irx_chg_90d"]),
                vix_level=float(row["vix_level"]),
                hist_o2o=float(row["hist_return_open_to_open"]),
                context_block="None (No-RAG control condition: rely exclusively on the current Beige Book and observable pre-query macro context above).",
                doc_id=did,
                beige_book_text=text_exc,
                citation_instruction="Do NOT cite historical Greenbooks or invent dates not present above.",
            )
            r_ids, r_lbls, r_pubs, r_outs = [], [], [], []
        else:
            scorecard = _format_district_scorecard(row)
            bog_block, analog_block, r_ids, r_lbls, r_pubs, r_outs = _select_top_analogs_and_bog(
                idx, panel, fomc_sc, fomc_txt, bb_txt, state_cols, X_state
            )
            prompt = DISTRICT_BOG_PROMPT.format(
                query_date=qdate,
                policy_regime=row["policy_regime"],
                irx_chg=float(row["irx_chg_90d"]),
                vix_level=float(row["vix_level"]),
                hist_o2o=float(row["hist_return_open_to_open"]),
                doc_id=did,
                district_scorecard=scorecard,
                bog_block=bog_block,
                analog_block=analog_block,
                beige_book_text=text_exc[:1600],
            )

        pred, valid, rationale, err, elapsed, p_toks, e_toks, m_id, m_dig = _call_qwen(prompt, model=QWEN_MODEL)
        rows.append({
            "doc_id": did,
            "query_date": qdate,
            "split": sp_lbl,
            "system": sys_name,
            "prediction": pred,
            "valid": valid,
            "rationale": rationale,
            "error": err,
            "retrieved_ids": ";".join(r_ids),
            "retrieved_labels": ";".join(r_lbls),
            "retrieved_pub_dates": ";".join(r_pubs),
            "retrieved_out_dates": ";".join(r_outs),
            "elapsed_sec": elapsed,
            "prompt_tokens": p_toks,
            "eval_tokens": e_toks,
            "cleaning_version": CLEANING_VERSION,
            "coverage_window": "v2_29y_1998_2026",
            "run_env": get_run_env(),
            "model_id": m_id,
            "model_digest": m_dig,
        })
        pd.DataFrame(rows, columns=OUTPUT_COLS).to_csv(QWEN_V2_PREDS_CSV, index=False)
        if step % 8 == 0 or step == len(todo):
            print(
                f"  [{step:2d}/{len(todo)}] {did} | {sys_name:30s} -> pred={pred:4s} valid={valid} "
                f"({elapsed:.1f}s, total {time.time()-t_start:.0f}s)"
            )

    out_df = pd.DataFrame(rows, columns=OUTPUT_COLS)
    out_df.to_csv(QWEN_V2_PREDS_CSV, index=False)
    print(f"[DONE LLM v2.0] Saved {len(out_df)} predictions -> {QWEN_V2_PREDS_CSV}")
    return out_df


if __name__ == "__main__":
    run_llm_district_experiment()
