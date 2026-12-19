"""
src/llm_experiments.py
Controlled LLM (Qwen2.5-7B-Instruct) Dual-Track RAG Ablation Suite
on the 40 Held-Out Test Beige Books (2021-2025).

Supports both cloud and local inference modes via `RUN_ENV`:
  - RUN_ENV=cloud: OpenAI-compatible vLLM / Vertex AI endpoint (`LLM_API_BASE`, `LLM_API_KEY`, `CLOUD_LLM_MODEL`).
  - RUN_ENV=local (local-only): pinned local Ollama GGUF (`qwen2.5:7b`, digest `845dbda0ea48...`).

Controlled Conditions (identical model, decoding seed=42, temperature=0, context=8192,
identical Beige Book text and observable pre-query macro state; ONLY retrieved context varies):
  1. No-RAG LLM (Qwen2.5-7B):                 No retrieved documents.
  2. GreenBook-RAG (BM25):                    Top-3 time-gated Greenbooks via Okapi BM25 (Ablation 2).
  3. GreenBook-RAG (DualTrack-FT):            Top-3 time-gated Greenbooks via trained DualTrackBiEncoder.
  4. BeigeBook-RAG (Source Swap, BM25):       Top-3 time-gated historical Beige Books via BM25 (Ablation 3).
  5. DualTrack InfoGap-RAG (GB-FT + BB-BM25): Top-2 trained-retriever Greenbooks (with paired historical
                                              Information Gap) + Top-2 recent time-gated Beige Books.
"""

import argparse
import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import torch
from transformers import AutoTokenizer

from src.baselines import LABELS
from src.data_cleaning import CLEANING_VERSION, COVERAGE_WINDOW_ID, PROCESSED_V1_CSV, load_v1_compat
from src.event_study import DEV_BEFORE, FINBERT_CACHE_CSV
from src.retrieval_train import (
    BASE_ENCODER_NAME,
    BM25Index,
    encode_documents,
    train_dual_track_retriever,
)
from src.runtime import get_run_env, resolve_device, resolve_llm_backend

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QWEN_MODEL = "qwen2.5:7b"
QWEN_PINNED_DIGEST = "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"
QWEN_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192}
QWEN_PREDS_CSV = os.path.join(ROOT_DIR, "results", "qwen25_predictions.csv")

CONTROLLED_PROMPT = """You are a quantitative macroeconomist evaluating Federal Reserve communications for 5-trading-day equity direction.

### TASK
Analyze the newly released Federal Reserve Beige Book below and predict the 5-trading-day forward direction of SPY (entry at first trading open strictly after {query_date}, exit five trading days later).

### LABEL DEFINITIONS (5-Trading-Day Forward SPY Return, T+1 Open to T+6 Open)
- "Up": return strictly greater than +1.0%
- "Down": return strictly less than -1.0%
- "Flat": return between -1.0% and +1.0% inclusive

Use all three labels ("Up", "Down", "Flat") according to the directional balance of macroeconomic momentum, inflation/rate pressure, financial stress (VIX), and historical analog outcomes rather than defaulting to "Flat".

### OBSERVABLE PRE-QUERY MACRO CONTEXT (KNOWN ON OR BEFORE {query_date})
- Monetary Policy Regime (trailing 90d T-bill change): {policy_regime} (90d yield change: {irx_chg:+.2f} pp)
- Pre-release VIX: {vix_level:.1f} | Prior 5d open-to-open SPY return: {hist_o2o:+.2%}

### TIME-GATED HISTORICAL ANALOGS (ALL PUBLIC AND OUTCOMES CLOSED PRIOR TO {query_date})
{context_block}

### CURRENT BEIGE BOOK RELEASE ({doc_id}, RELEASE DATE: {query_date})
{beige_book_text}

### OUTPUT REQUIREMENTS
Respond with ONLY a valid JSON object matching this exact schema (no markdown fences, no extra keys):
{{
  "prediction": "Up" | "Down" | "Flat",
  "rationale": "Concise 2-4 sentence macroeconomic justification. {citation_instruction}"
}}
"""

OUTPUT_COLS = [
    "doc_id",
    "query_date",
    "split",
    "system",
    "prediction",
    "valid",
    "rationale",
    "error",
    "retrieved_ids",
    "retrieved_labels",
    "retrieved_pub_dates",
    "retrieved_out_dates",
    "elapsed_sec",
    "prompt_tokens",
    "eval_tokens",
    "cleaning_version",
    "coverage_window",
    "run_env",
    "model_id",
    "model_digest",
]


def _format_gb_chunk(rank: int, row: pd.Series, by_id: pd.DataFrame) -> str:
    pid = str(row.get("paired_doc_id", ""))
    gap_str = ""
    if pid and pid in by_id.index:
        gap = float(row["finbert_net"]) - float(by_id.loc[pid, "finbert_net"])
        gap_str = f" | historical_info_gap(GB-BB_FinBERT): {gap:+.3f}"
    excerpt = str(row["text"])[:850].rsplit(" ", 1)[0]
    return (
        f"[{rank}] doc_id: {row['doc_id']} (Track: Greenbook) | meeting_date: {row['meeting_date']} | "
        f"public_release_date: {row['public_release_date']} | outcome_end_date: {row['outcome_end_date']} | "
        f"policy_regime: {row['policy_regime']} | contemp_5d_SPY_Outcome: {row['contemp_label']} "
        f"({float(row['contemp_5d_return']) * 100:+.2f}%, closed {row['contemp_outcome_end_date']}){gap_str}\n"
        f"Excerpt: {excerpt}"
    )


def _format_bb_chunk(rank: int, row: pd.Series) -> str:
    excerpt = str(row["text"])[:850].rsplit(" ", 1)[0]
    return (
        f"[{rank}] doc_id: {row['doc_id']} (Track: Historical BeigeBook) | "
        f"public_release_date: {row['public_release_date']} | outcome_end_date: {row['outcome_end_date']} | "
        f"policy_regime: {row['policy_regime']} | realized_5d_SPY_Outcome: {row['target_label']} "
        f"({float(row['forward_5d_return']) * 100:+.2f}%)\n"
        f"Excerpt: {excerpt}"
    )


def _call_qwen(prompt: str, model: str = QWEN_MODEL) -> Tuple[str, bool, str, str, float, int, int, str, str]:
    """
    Calls Qwen2.5-7B-Instruct via:
      - RUN_ENV=cloud: OpenAI-compatible vLLM / Vertex AI endpoint (`LLM_API_BASE` + optional `LLM_API_KEY`).
      - RUN_ENV=local: local-only Ollama runtime (never called under RUN_ENV=cloud).
    Returns: (prediction, valid, rationale, error, elapsed_sec, prompt_tokens, eval_tokens, model_id, model_digest)
    """
    env = get_run_env()
    backend = resolve_llm_backend(env)
    t0 = time.time()

    if env == "cloud":
        api_base = backend["api_base"].rstrip("/")
        cloud_model = backend["model"]
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": cloud_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "seed": 42,
            "response_format": {"type": "json_object"},
        }
        resp = requests.post(f"{api_base}/chat/completions", headers=headers, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        dt = round(time.time() - t0, 3)
        usage = data.get("usage", {})
        p_toks = int(usage.get("prompt_tokens") or 0)
        e_toks = int(usage.get("completion_tokens") or 0)
        raw = data["choices"][0]["message"]["content"]
        model_id = str(data.get("model", cloud_model))
        model_digest = os.getenv("CLOUD_LLM_DIGEST", "vllm_hf_weights")
    else:
        import ollama  # local-only runtime

        local_model = backend["model"] or model
        resp = ollama.chat(
            model=local_model,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options=dict(QWEN_OPTIONS),
        )
        dt = round(time.time() - t0, 3)
        p_toks = int(resp.get("prompt_eval_count") or 0)
        e_toks = int(resp.get("eval_count") or 0)
        raw = resp["message"]["content"]
        model_id = local_model
        model_digest = QWEN_PINNED_DIGEST

    try:
        parsed = json.loads(raw)
        pred = str(parsed.get("prediction", "")).strip().capitalize()
        rat = str(parsed.get("rationale", "") or "").strip()
        if pred not in LABELS or not rat:
            return "Flat", False, rat, f"Invalid schema: {raw[:120]}", dt, p_toks, e_toks, model_id, model_digest
        return pred, True, rat, "", dt, p_toks, e_toks, model_id, model_digest
    except Exception as exc:
        return "Flat", False, "", f"JSON error: {exc}", dt, p_toks, e_toks, model_id, model_digest


def run_controlled_qwen_experiments(
    df: pd.DataFrame,
    out_csv: str = QWEN_PREDS_CSV,
    splits: Tuple[str, ...] = ("test",),
    conditions: Tuple[str, ...] = (
        "No-RAG LLM (Qwen2.5-7B)",
        "GreenBook-RAG (BM25)",
        "GreenBook-RAG (DualTrack-FT)",
        "BeigeBook-RAG (Source Swap)",
        "DualTrack InfoGap-RAG",
    ),
) -> pd.DataFrame:
    scores_df = pd.read_csv(FINBERT_CACHE_CSV)
    merged = df.merge(scores_df.drop(columns=["source"]), on="doc_id", how="left")
    by_id = merged.set_index("doc_id")
    gb_df = merged[merged["source"] == "Greenbook"].reset_index(drop=True)
    bb_df = merged[merged["source"] == "BeigeBook"].reset_index(drop=True)

    device = resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(BASE_ENCODER_NAME)
    ft_model, _, _ = train_dual_track_retriever(df, force_retrain=False)

    gb_ft = encode_documents(ft_model, tokenizer, gb_df["text"].tolist(), device, chunked=True)
    bb_ft = encode_documents(ft_model, tokenizer, bb_df["text"].tolist(), device, chunked=True)
    bm25_gb = BM25Index(gb_df["text"].tolist())
    bm25_bb = BM25Index(bb_df["text"].tolist())

    gb_pub = pd.to_datetime(gb_df["public_release_date"])
    gb_out = pd.to_datetime(gb_df["outcome_end_date"])
    gb_cout = pd.to_datetime(gb_df["contemp_outcome_end_date"])
    bb_pub = pd.to_datetime(bb_df["public_release_date"])
    bb_out = pd.to_datetime(bb_df["outcome_end_date"])

    # Determine target Beige Book indices
    q_dates = pd.to_datetime(bb_df["public_release_date"])
    selected_indices: List[Tuple[int, str]] = []
    for idx_i in range(len(bb_df)):
        qd = q_dates.iloc[idx_i]
        sp = "test" if qd >= pd.Timestamp(DEV_BEFORE) else "dev"
        if sp in splits and (sp == "test" or qd >= pd.Timestamp("2018-01-01")):
            selected_indices.append((idx_i, sp))

    done_keys = set()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv, dtype=str, keep_default_na=False)
        for _, pr in prev.iterrows():
            done_keys.add((pr["system"], pr["doc_id"]))
        if done_keys:
            print(f"[RESUME] Found {len(done_keys)} completed rows in {out_csv}.")

    total_calls = len(selected_indices) * len(conditions)
    completed = 0
    t_start = time.time()

    for cond in conditions:
        for bb_idx, split_name in selected_indices:
            row = bb_df.iloc[bb_idx]
            doc_id = str(row["doc_id"])
            q_str = str(row["public_release_date"])
            q_dt = pd.Timestamp(q_str)
            completed += 1
            if (cond, doc_id) in done_keys:
                continue

            # Strict time-gated retrieval per condition
            ret_ids: List[str] = []
            ret_labels: List[str] = []
            ret_pubs: List[str] = []
            ret_outs: List[str] = []
            chunks: List[str] = []

            if cond == "No-RAG LLM (Qwen2.5-7B)":
                context_block = "None provided for this control condition."
            elif cond == "GreenBook-RAG (BM25)":
                elig = np.where((gb_pub < q_dt) & (gb_out < q_dt) & (gb_cout < q_dt))[0]
                sc = bm25_gb.score_all(str(row["text"]))[elig]
                top = elig[np.argsort(-sc)[:3]]
                for rank_i, g_idx in enumerate(top, 1):
                    gr = gb_df.iloc[g_idx]
                    assert pd.Timestamp(gr["public_release_date"]) < q_dt and pd.Timestamp(gr["outcome_end_date"]) < q_dt
                    chunks.append(_format_gb_chunk(rank_i, gr, by_id))
                    ret_ids.append(str(gr["doc_id"]))
                    ret_labels.append(str(gr["contemp_label"]))
                    ret_pubs.append(str(gr["public_release_date"]))
                    ret_outs.append(str(gr["outcome_end_date"]))
                context_block = "\n\n".join(chunks)
            elif cond == "GreenBook-RAG (DualTrack-FT)":
                elig = np.where((gb_pub < q_dt) & (gb_out < q_dt) & (gb_cout < q_dt))[0]
                sc = gb_ft[elig] @ bb_ft[bb_idx]
                top = elig[np.argsort(-sc)[:3]]
                for rank_i, g_idx in enumerate(top, 1):
                    gr = gb_df.iloc[g_idx]
                    assert pd.Timestamp(gr["public_release_date"]) < q_dt and pd.Timestamp(gr["outcome_end_date"]) < q_dt
                    chunks.append(_format_gb_chunk(rank_i, gr, by_id))
                    ret_ids.append(str(gr["doc_id"]))
                    ret_labels.append(str(gr["contemp_label"]))
                    ret_pubs.append(str(gr["public_release_date"]))
                    ret_outs.append(str(gr["outcome_end_date"]))
                context_block = "\n\n".join(chunks)
            elif cond == "BeigeBook-RAG (Source Swap)":
                elig = np.where((bb_pub < q_dt) & (bb_out < q_dt))[0]
                sc = bm25_bb.score_all(str(row["text"]))[elig]
                top = elig[np.argsort(-sc)[:3]]
                for rank_i, b_idx in enumerate(top, 1):
                    br = bb_df.iloc[b_idx]
                    assert pd.Timestamp(br["public_release_date"]) < q_dt and pd.Timestamp(br["outcome_end_date"]) < q_dt
                    chunks.append(_format_bb_chunk(rank_i, br))
                    ret_ids.append(str(br["doc_id"]))
                    ret_labels.append(str(br["target_label"]))
                    ret_pubs.append(str(br["public_release_date"]))
                    ret_outs.append(str(br["outcome_end_date"]))
                context_block = "\n\n".join(chunks)
            elif cond == "DualTrack InfoGap-RAG":
                elig_gb = np.where((gb_pub < q_dt) & (gb_out < q_dt) & (gb_cout < q_dt))[0]
                top_gb = elig_gb[np.argsort(-(gb_ft[elig_gb] @ bb_ft[bb_idx]))[:2]]
                elig_bb = np.where((bb_pub < q_dt) & (bb_out < q_dt))[0]
                top_bb = elig_bb[np.argsort(-bm25_bb.score_all(str(row["text"]))[elig_bb])[:2]]
                rank_i = 0
                for g_idx in top_gb:
                    rank_i += 1
                    gr = gb_df.iloc[g_idx]
                    assert pd.Timestamp(gr["public_release_date"]) < q_dt and pd.Timestamp(gr["outcome_end_date"]) < q_dt
                    chunks.append(_format_gb_chunk(rank_i, gr, by_id))
                    ret_ids.append(str(gr["doc_id"]))
                    ret_labels.append(str(gr["contemp_label"]))
                    ret_pubs.append(str(gr["public_release_date"]))
                    ret_outs.append(str(gr["outcome_end_date"]))
                for b_idx in top_bb:
                    rank_i += 1
                    br = bb_df.iloc[b_idx]
                    assert pd.Timestamp(br["public_release_date"]) < q_dt and pd.Timestamp(br["outcome_end_date"]) < q_dt
                    chunks.append(_format_bb_chunk(rank_i, br))
                    ret_ids.append(str(br["doc_id"]))
                    ret_labels.append(str(br["target_label"]))
                    ret_pubs.append(str(br["public_release_date"]))
                    ret_outs.append(str(br["outcome_end_date"]))
                context_block = "\n\n".join(chunks)
            else:
                raise ValueError(f"Unknown condition: {cond}")

            bb_excerpt = str(row["text"])[:1800].rsplit(" ", 1)[0]
            if cond == "No-RAG LLM (Qwen2.5-7B)":
                cit_instr = (
                    "Rely strictly on the current Beige Book and observable macro context above; "
                    "do not invent any historical document ID, Greenbook date, or past SPY return."
                )
            else:
                cit_instr = (
                    "Explicitly cite at least one supplied analog doc_id (exact format e.g. GB_YYYY_MM_DD "
                    "or BB_YYYY_MM_DD) and its public_release_date, and ground every factual claim strictly "
                    "in the supplied text without inventing dates or returns."
                )
            prompt = CONTROLLED_PROMPT.format(
                query_date=q_str,
                policy_regime=row["policy_regime"],
                irx_chg=float(row["irx_chg_90d"]),
                vix_level=float(row["vix_level"]),
                hist_o2o=float(row["hist_return_open_to_open"]),
                context_block=context_block,
                doc_id=doc_id,
                beige_book_text=bb_excerpt,
                citation_instruction=cit_instr,
            )

            pred, valid, rat, err, dt, p_toks, e_toks, model_id, model_digest = _call_qwen(prompt)
            rec = {
                "doc_id": doc_id,
                "query_date": q_str,
                "split": split_name,
                "system": cond,
                "prediction": pred,
                "valid": valid,
                "rationale": rat,
                "error": err,
                "retrieved_ids": ";".join(ret_ids),
                "retrieved_labels": ";".join(ret_labels),
                "retrieved_pub_dates": ";".join(ret_pubs),
                "retrieved_out_dates": ";".join(ret_outs),
                "elapsed_sec": dt,
                "prompt_tokens": p_toks,
                "eval_tokens": e_toks,
                "cleaning_version": CLEANING_VERSION,
                "coverage_window": COVERAGE_WINDOW_ID,
                "run_env": get_run_env(),
                "model_id": model_id,
                "model_digest": model_digest,
            }
            os.makedirs(os.path.dirname(out_csv), exist_ok=True)
            pd.DataFrame([rec], columns=OUTPUT_COLS).to_csv(
                out_csv, mode="a", header=not os.path.exists(out_csv), index=False
            )
            if completed % 10 == 0 or completed == 1 or completed == total_calls:
                print(
                    f"[{completed:3d}/{total_calls}] {cond:28s} | {doc_id} -> {pred:4s} "
                    f"(gold={row['target_label']:4s}, {dt:.2f}s, {p_toks}+{e_toks} tok)"
                )

    print(f"[DONE] All {total_calls} controlled Qwen2.5-7B calls complete in {time.time() - t_start:.1f}s -> {out_csv}")
    return pd.read_csv(out_csv)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=QWEN_PREDS_CSV)
    args = parser.parse_args()
    df = load_v1_compat(PROCESSED_V1_CSV)
    run_controlled_qwen_experiments(df, out_csv=args.out, splits=("test",))


if __name__ == "__main__":
    main()
