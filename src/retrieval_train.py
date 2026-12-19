"""
src/retrieval_train.py
Dual-Track Contrastive Retriever Training & Pre-Specified Retrieval Evaluation
(Recall@k, MRR, Precision@k, nDCG@k) for GreenBook-FinRAG.

Addresses:
- Proposal Ablation 2: Sparse BM25 vs. Frozen Dense (all-MiniLM-L6-v2) vs. Hybrid RRF vs.
  Trained Dual-Track Contrastive Retriever (GreenBook-MiniLM-FT).
- Proposal Ablation 3: Information Source Swap (Time-Gated Greenbooks vs. Time-Gated Beige Books).
- TA Comment #3: Objective, pre-specified relevance judgments defined BEFORE running retrieval:
    (1A) Cross-Document FOMC Alignment (Unseen 2018-2020 cycles, n=24, pool=168 Greenbooks):
         rel=1 iff retrieved Greenbook is the exact contemporaneous FOMC meeting for BeigeBook_t.
    (1B) Time-Gated Macro-Regime Retrieval (Held-out Test 2021-2025, n=40, strict time gate):
         rel=1 iff retrieved document matches query's observable pre-query monetary-policy regime
         (Hiking / Cutting / Holding, defined from trailing 90-day ^IRX yield change <= q).

Zero Leakage Guarantee:
- Contrastive fine-tuning uses ONLY 2006-2017 (Train, n=96) paired (BeigeBook_t, Greenbook_t)
  cycles and their observable pre-2018 policy regimes. Dev (2018-2020) and Held-out Test
  (2021-2025) documents are NEVER seen during training.
"""

import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.data_cleaning import (
    CLEANING_VERSION,
    COVERAGE_WINDOW_ID,
    INTERIM_DIR,
    PROCESSED_V1_CSV,
    load_v1_compat,
)
from src.event_study import DEV_BEFORE, TRAIN_BEFORE
from src.runtime import get_run_env, resolve_device

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHECKPOINT_DIR = os.path.join(INTERIM_DIR, "checkpoints", "greenbook_minilm_ft_v1")
RETRIEVAL_RESULTS_JSON = os.path.join(ROOT_DIR, "results", "retrieval_evaluation.json")
SEED = 42


# ---------------------------------------------------------------------------
# Pure-Python Okapi BM25 (Proposal Ablation 2 — zero external dependency drift)
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z\-]{1,}")
STOPWORDS = {
    "the", "and", "of", "to", "in", "a", "for", "that", "on", "is", "as", "with", "by",
    "at", "from", "are", "was", "were", "be", "this", "it", "an", "or", "has", "have",
    "had", "not", "but", "their", "its", "also", "been", "which", "more", "than", "over",
    "since", "some", "most", "many", "several", "while", "about", "into", "through",
}


def tokenize_bm25(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(str(text)) if t.lower() not in STOPWORDS]


class BM25Index:
    """Standard Okapi BM25 retriever (k1=1.5, b=0.75) with exact subset masking for time-gating."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.tokenized = [tokenize_bm25(d) for d in docs]
        self.n_docs = len(self.tokenized)
        self.doc_lens = np.array([len(toks) for toks in self.tokenized], dtype=float)
        self.avgdl = float(self.doc_lens.mean()) if self.n_docs else 1.0
        self.tf: List[Dict[str, int]] = []
        df: Dict[str, int] = {}
        for toks in self.tokenized:
            counts: Dict[str, int] = {}
            for tok in toks:
                counts[tok] = counts.get(tok, 0) + 1
            self.tf.append(counts)
            for tok in counts:
                df[tok] = df.get(tok, 0) + 1
        self.idf = {
            tok: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

    def score_all(self, query_text: str) -> np.ndarray:
        q_toks = tokenize_bm25(query_text)
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for tok in q_toks:
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for i, counts in enumerate(self.tf):
                tf = counts.get(tok, 0)
                if tf:
                    denom = tf + self.k1 * (1.0 - self.b + self.b * self.doc_lens[i] / self.avgdl)
                    scores[i] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


# ---------------------------------------------------------------------------
# Chunked Dual-Encoder (solves 256-token truncation) + Contrastive Fine-Tuning
# ---------------------------------------------------------------------------

def split_text_chunks(text: str, chunk_words: int = 160, stride_words: int = 120) -> List[str]:
    """Splits a ~600-word Fed document into overlapping ~160-word passages covering 100% of text."""
    words = str(text).split()
    if len(words) <= chunk_words:
        return [str(text)]
    chunks = []
    start = 0
    while start < len(words):
        chunk = " ".join(words[start : start + chunk_words])
        chunks.append(chunk)
        if start + chunk_words >= len(words):
            break
        start += stride_words
    return chunks


def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


class DualTrackBiEncoder(nn.Module):
    """
    Fine-tunable MiniLM bi-encoder with a lightweight residual domain projection head.
    Encodes full 4,000-character Federal Reserve documents via overlapping chunk pooling,
    trained strictly on 2006-2017 paired (BeigeBook_t, Greenbook_t) FOMC cycles with
    Symmetric InfoNCE + Macro-Regime Supervised Contrastive Loss.
    """

    def __init__(self, base_model: str = BASE_ENCODER_NAME, proj_dim: int = 384):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model, attn_implementation="eager")
        hidden = self.encoder.config.hidden_size
        # Residual linear adapter initialized near identity so pretrained semantics are preserved
        self.proj = nn.Sequential(
            nn.Linear(hidden, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, hidden),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def encode_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = _mean_pool(out.last_hidden_state, attention_mask)
        adapted = pooled + 0.5 * self.proj(pooled)
        return F.normalize(adapted, p=2, dim=-1)


@torch.no_grad()
def encode_documents(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    device: str,
    chunked: bool = True,
    max_length: int = 256,
    batch_size: int = 32,
) -> np.ndarray:
    """Encodes a list of documents into L2-normalized embeddings (optionally chunk-pooled)."""
    model.eval()
    all_chunks: List[str] = []
    doc_slices: List[Tuple[int, int]] = []
    for txt in texts:
        chunks = split_text_chunks(txt) if chunked else [str(txt)]
        s = len(all_chunks)
        all_chunks.extend(chunks)
        doc_slices.append((s, len(all_chunks)))

    chunk_vecs = []
    for i in range(0, len(all_chunks), batch_size):
        enc = tokenizer(
            all_chunks[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        if isinstance(model, DualTrackBiEncoder):
            v = model.encode_batch(enc["input_ids"], enc["attention_mask"])
        else:
            out = model(**enc)
            v = F.normalize(_mean_pool(out.last_hidden_state, enc["attention_mask"]), p=2, dim=-1)
        chunk_vecs.append(v.cpu().numpy())

    mat = np.vstack(chunk_vecs)
    doc_vecs = np.zeros((len(texts), mat.shape[1]), dtype=np.float32)
    for idx, (s, e) in enumerate(doc_slices):
        avg = mat[s:e].mean(axis=0)
        norm = np.linalg.norm(avg)
        doc_vecs[idx] = avg / max(norm, 1e-12)
    return doc_vecs


def train_dual_track_retriever(
    df: pd.DataFrame,
    epochs: int = 18,
    batch_size: int = 24,
    lr: float = 3e-5,
    regime_weight: float = 0.40,
    seed: int = SEED,
    force_retrain: bool = False,
) -> Tuple[DualTrackBiEncoder, Any, Dict[str, Any]]:
    """
    Trains DualTrackBiEncoder strictly on pre-2018 paired (BeigeBook_t, Greenbook_t) cycles
    on the configured compute device (`cuda`/`cpu` in cloud; `mps`/`cpu` in local).
    Zero Dev (2018-2020) or Test (2021-2025) documents enter training.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(BASE_ENCODER_NAME)
    model = DualTrackBiEncoder(BASE_ENCODER_NAME).to(device)

    ckpt_file = os.path.join(CHECKPOINT_DIR, "model.pt")
    meta_file = os.path.join(CHECKPOINT_DIR, "train_meta.json")
    if os.path.exists(ckpt_file) and os.path.exists(meta_file) and not force_retrain:
        model.load_state_dict(torch.load(ckpt_file, map_location=device))
        with open(meta_file, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        print(f"[Retriever] Loaded trained checkpoint from {ckpt_file}")
        return model, tokenizer, meta

    by_id = df.set_index("doc_id")
    bb_train = df[
        (df["source"] == "BeigeBook")
        & (pd.to_datetime(df["public_release_date"]) < TRAIN_BEFORE)
        & (df["paired_doc_id"].astype(str).str.len() > 0)
    ].reset_index(drop=True)

    # Pre-chunk training documents so each epoch randomly samples passages (data augmentation + full coverage)
    regime_map = {"Holding": 0, "Hiking": 1, "Cutting": 2}
    pairs = []
    for _, r in bb_train.iterrows():
        gid = str(r["paired_doc_id"])
        gb_row = by_id.loc[gid]
        pairs.append(
            {
                "bb_chunks": split_text_chunks(str(r["text"])),
                "gb_chunks": split_text_chunks(str(gb_row["text"])),
                "regime": regime_map[str(r["policy_regime"])],
            }
        )

    # Freeze bottom 2 transformer layers for strong generalization on 96 pairs; fine-tune top 4 + adapter
    for name, p in model.encoder.named_parameters():
        if any(f"layer.{i}." in name for i in (0, 1)) or "embeddings." in name:
            p.requires_grad = False

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.02
    )
    rng = np.random.default_rng(seed)

    t0 = time.time()
    loss_history = []
    model.train()
    for ep in range(epochs):
        perm = rng.permutation(len(pairs))
        ep_losses = []
        for start in range(0, len(pairs), batch_size):
            batch_idx = perm[start : start + batch_size]
            if len(batch_idx) < 4:
                continue
            bb_batch = [pairs[i]["bb_chunks"][int(rng.integers(0, len(pairs[i]["bb_chunks"])))] for i in batch_idx]
            gb_batch = [pairs[i]["gb_chunks"][int(rng.integers(0, len(pairs[i]["gb_chunks"])))] for i in batch_idx]
            regimes = torch.tensor([pairs[i]["regime"] for i in batch_idx], dtype=torch.long, device=device)

            enc_bb = tokenizer(bb_batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            enc_gb = tokenizer(gb_batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)

            z_bb = model.encode_batch(enc_bb["input_ids"], enc_bb["attention_mask"])
            z_gb = model.encode_batch(enc_gb["input_ids"], enc_gb["attention_mask"])

            scale = model.logit_scale.exp().clamp(max=50.0)
            logits = scale * (z_bb @ z_gb.T)
            targets = torch.arange(len(batch_idx), device=device)
            # 1. Symmetric cross-document InfoNCE (BeigeBook_t <-> Greenbook_t)
            loss_nce = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))

            # 2. Macro-regime supervised contrastive loss (aligns documents sharing Hiking/Cutting/Holding regime)
            z_all = torch.cat([z_bb, z_gb], dim=0)
            r_all = torch.cat([regimes, regimes], dim=0)
            sim_all = (z_all @ z_all.T) * 10.0
            n_all = len(r_all)
            eye_mask = torch.eye(n_all, dtype=torch.bool, device=device)
            pos_mask = (r_all.unsqueeze(0) == r_all.unsqueeze(1)) & (~eye_mask)
            sim_masked = sim_all.masked_fill(eye_mask, -1e9)
            log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
            pos_cnt = pos_mask.sum(dim=1)
            valid_rows = pos_cnt > 0
            if valid_rows.any():
                loss_reg = -(log_prob * pos_mask.float()).sum(dim=1)[valid_rows] / pos_cnt[valid_rows].float()
                loss_reg = loss_reg.mean()
            else:
                loss_reg = torch.tensor(0.0, device=device)

            loss = loss_nce + regime_weight * loss_reg
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_losses.append(float(loss.item()))
        loss_history.append(round(float(np.mean(ep_losses)), 4))

    elapsed = round(time.time() - t0, 2)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.save(model.state_dict(), ckpt_file)
    meta = {
        "base_model": BASE_ENCODER_NAME,
        "cleaning_version": CLEANING_VERSION,
        "coverage_window": COVERAGE_WINDOW_ID,
        "run_env": get_run_env(),
        "device": device,
        "train_pairs": int(len(pairs)),
        "train_before": TRAIN_BEFORE,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "regime_weight": regime_weight,
        "seed": seed,
        "train_seconds": elapsed,
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
        "loss_history": loss_history,
    }
    with open(meta_file, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[Retriever] Trained DualTrackBiEncoder on {len(pairs)} pairs ({device}) in {elapsed}s: loss {loss_history[0]:.3f} -> {loss_history[-1]:.3f}")
    return model, tokenizer, meta


# ---------------------------------------------------------------------------
# Retrieval Metrics & Paired Event Bootstrap
# ---------------------------------------------------------------------------

def _dcg(rels: Sequence[int]) -> float:
    return sum(rel / math.log2(rank + 2) for rank, rel in enumerate(rels))


def compute_ranking_metrics(
    ranked_rels: List[List[int]],
    total_positives_per_query: Sequence[int],
    ks: Sequence[int] = (1, 3, 5, 10),
    n_boot: int = 10_000,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Computes Recall@k, Hit@k, Precision@k, MRR, and nDCG@k with 95% event bootstrap CIs."""
    n = len(ranked_rels)
    per_q = {f"recall@{k}": [] for k in ks}
    per_q.update({f"hit@{k}": [] for k in ks})
    per_q.update({f"precision@{k}": [] for k in ks})
    per_q.update({f"ndcg@{k}": [] for k in ks})
    per_q["mrr"] = []

    for rels, n_pos in zip(ranked_rels, total_positives_per_query):
        # MRR (full ranked list)
        rr = 0.0
        for rank, rel in enumerate(rels):
            if rel > 0:
                rr = 1.0 / (rank + 1)
                break
        per_q["mrr"].append(rr)
        for k in ks:
            top = rels[:k]
            hits = sum(1 for r in top if r > 0)
            per_q[f"hit@{k}"].append(1.0 if hits > 0 else 0.0)
            per_q[f"precision@{k}"].append(hits / max(k, 1))
            per_q[f"recall@{k}"].append(hits / max(min(n_pos, k), 1) if n_pos > 0 else 0.0)
            ideal = [1] * min(n_pos, k)
            idcg = _dcg(ideal)
            per_q[f"ndcg@{k}"].append(_dcg(top) / idcg if idcg > 0 else 0.0)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    summary: Dict[str, Any] = {"n_queries": n, "per_query": per_q}
    for m, vals in per_q.items():
        arr = np.asarray(vals, dtype=float)
        boot_means = arr[idx].mean(axis=1)
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        summary[m] = float(arr.mean())
        summary[f"{m}_ci95"] = [float(lo), float(hi)]
    return summary


def paired_retrieval_bootstrap(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 10_000,
    seed: int = SEED,
) -> Dict[str, Any]:
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    diff = a - b
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n_boot, len(a)))
    b_diff = diff[idx].mean(axis=1)
    lo, hi = np.percentile(b_diff, [2.5, 97.5])
    return {
        "diff": float(diff.mean()),
        "diff_ci95": [float(lo), float(hi)],
        "p_value": float((b_diff <= 0).mean()),
    }


def _rrf_rank(scores_a: np.ndarray, scores_b: np.ndarray, rrf_k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion of two score vectors (higher is better)."""
    order_a = np.argsort(-scores_a)
    order_b = np.argsort(-scores_b)
    ranks_a = np.empty_like(order_a)
    ranks_b = np.empty_like(order_b)
    ranks_a[order_a] = np.arange(1, len(order_a) + 1)
    ranks_b[order_b] = np.arange(1, len(order_b) + 1)
    return 1.0 / (rrf_k + ranks_a) + 1.0 / (rrf_k + ranks_b)


def evaluate_all_retrievers(df: pd.DataFrame, force_retrain: bool = False) -> Dict[str, Any]:
    """Runs both pre-specified retrieval benchmarks across BM25, Frozen Dense, Hybrid RRF, and Trained Dual-Track."""
    device = resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(BASE_ENCODER_NAME)
    frozen_model = AutoModel.from_pretrained(BASE_ENCODER_NAME, attn_implementation="eager").to(device).eval()

    ft_model, _, train_meta = train_dual_track_retriever(df, force_retrain=force_retrain)

    gb_df = df[df["source"] == "Greenbook"].reset_index(drop=True)
    bb_df = df[df["source"] == "BeigeBook"].reset_index(drop=True)

    # Precompute embeddings for all Greenbooks & Beige Books under 3 neural encoders
    gb_frozen_256 = encode_documents(frozen_model, tokenizer, gb_df["text"].tolist(), device, chunked=False)
    bb_frozen_256 = encode_documents(frozen_model, tokenizer, bb_df["text"].tolist(), device, chunked=False)

    gb_frozen_chk = encode_documents(frozen_model, tokenizer, gb_df["text"].tolist(), device, chunked=True)
    bb_frozen_chk = encode_documents(frozen_model, tokenizer, bb_df["text"].tolist(), device, chunked=True)

    gb_ft_chk = encode_documents(ft_model, tokenizer, gb_df["text"].tolist(), device, chunked=True)
    bb_ft_chk = encode_documents(ft_model, tokenizer, bb_df["text"].tolist(), device, chunked=True)

    bm25_gb = BM25Index(gb_df["text"].tolist())
    bm25_bb = BM25Index(bb_df["text"].tolist())

    # ------------------------------------------------------------------
    # Benchmark 1A: Cross-Document FOMC Alignment on Unseen 2018-2020 Cycles (n=24, pool=168 GBs)
    # ------------------------------------------------------------------
    q_dates = pd.to_datetime(bb_df["public_release_date"])
    dev_idx = np.where((q_dates >= TRAIN_BEFORE) & (q_dates < DEV_BEFORE))[0]
    gb_ids = gb_df["doc_id"].tolist()

    b1a_methods: Dict[str, List[List[int]]] = {
        "BM25 (sparse)": [],
        "Frozen MiniLM (256-tok)": [],
        "Frozen MiniLM (chunked)": [],
        "Hybrid RRF (BM25 + Frozen)": [],
        "Trained DualTrack-FT": [],
        "Hybrid RRF (BM25 + DualTrack-FT)": [],
    }
    for i in dev_idx:
        target_gb = str(bb_df.loc[i, "paired_doc_id"])
        s_bm25 = bm25_gb.score_all(str(bb_df.loc[i, "text"]))
        s_f256 = gb_frozen_256 @ bb_frozen_256[i]
        s_fchk = gb_frozen_chk @ bb_frozen_chk[i]
        s_ft = gb_ft_chk @ bb_ft_chk[i]
        s_hyb_f = _rrf_rank(s_bm25, s_fchk)
        s_hyb_ft = _rrf_rank(s_bm25, s_ft)

        for name, sc in (
            ("BM25 (sparse)", s_bm25),
            ("Frozen MiniLM (256-tok)", s_f256),
            ("Frozen MiniLM (chunked)", s_fchk),
            ("Hybrid RRF (BM25 + Frozen)", s_hyb_f),
            ("Trained DualTrack-FT", s_ft),
            ("Hybrid RRF (BM25 + DualTrack-FT)", s_hyb_ft),
        ):
            order = np.argsort(-sc)
            rels = [1 if gb_ids[j] == target_gb else 0 for j in order]
            b1a_methods[name].append(rels)

    b1a_metrics = {
        name: compute_ranking_metrics(rels, [1] * len(rels), ks=(1, 3, 5, 10))
        for name, rels in b1a_methods.items()
    }
    b1a_paired = {
        "DualTrack-FT_minus_Frozen256": {
            m: paired_retrieval_bootstrap(
                b1a_metrics["Trained DualTrack-FT"]["per_query"][m],
                b1a_metrics["Frozen MiniLM (256-tok)"]["per_query"][m],
            )
            for m in ("mrr", "recall@1", "recall@3", "recall@5")
        },
        "DualTrack-FT_minus_BM25": {
            m: paired_retrieval_bootstrap(
                b1a_metrics["Trained DualTrack-FT"]["per_query"][m],
                b1a_metrics["BM25 (sparse)"]["per_query"][m],
            )
            for m in ("mrr", "recall@1", "recall@3", "recall@5")
        },
        "HybridFT_minus_Frozen256": {
            m: paired_retrieval_bootstrap(
                b1a_metrics["Hybrid RRF (BM25 + DualTrack-FT)"]["per_query"][m],
                b1a_metrics["Frozen MiniLM (256-tok)"]["per_query"][m],
            )
            for m in ("mrr", "recall@1", "recall@3", "recall@5")
        },
    }

    # ------------------------------------------------------------------
    # Benchmark 1B: Strictly Time-Gated Macro-Regime Retrieval on Held-Out Test 2021-2025 (n=40)
    # Compare Greenbook corpus (5-year embargo) vs BeigeBook corpus (Source Swap, no 5-year embargo)
    # ------------------------------------------------------------------
    test_idx = np.where(q_dates >= DEV_BEFORE)[0]
    gb_pub_dt = pd.to_datetime(gb_df["public_release_date"])
    gb_out_dt = pd.to_datetime(gb_df["outcome_end_date"])
    gb_regimes = gb_df["policy_regime"].tolist()

    bb_pub_dt = pd.to_datetime(bb_df["public_release_date"])
    bb_out_dt = pd.to_datetime(bb_df["outcome_end_date"])
    bb_regimes = bb_df["policy_regime"].tolist()

    b1b_gb_methods: Dict[str, List[List[int]]] = {
        "BM25 (sparse, GB)": [],
        "Frozen MiniLM (256-tok, GB)": [],
        "Frozen MiniLM (chunked, GB)": [],
        "Trained DualTrack-FT (GB)": [],
        "Hybrid RRF (BM25+FT, GB)": [],
    }
    b1b_gb_pos: List[int] = []

    b1b_bb_methods: Dict[str, List[List[int]]] = {
        "BM25 (sparse, BB-swap)": [],
        "Frozen MiniLM (256-tok, BB-swap)": [],
        "Trained DualTrack-FT (BB-swap)": [],
    }
    b1b_bb_pos: List[int] = []

    for i in test_idx:
        q_dt = pd.to_datetime(bb_df.loc[i, "public_release_date"])
        q_reg = str(bb_df.loc[i, "policy_regime"])

        # Strict time gate on Greenbook corpus: public_release_date < q AND outcome_end_date < q
        elig_gb = np.where((gb_pub_dt < q_dt) & (gb_out_dt < q_dt))[0]
        b1b_gb_pos.append(sum(1 for j in elig_gb if gb_regimes[j] == q_reg))

        s_bm25 = bm25_gb.score_all(str(bb_df.loc[i, "text"]))[elig_gb]
        s_f256 = (gb_frozen_256[elig_gb] @ bb_frozen_256[i])
        s_fchk = (gb_frozen_chk[elig_gb] @ bb_frozen_chk[i])
        s_ft = (gb_ft_chk[elig_gb] @ bb_ft_chk[i])
        s_hyb = _rrf_rank(s_bm25, s_ft)

        for name, sc in (
            ("BM25 (sparse, GB)", s_bm25),
            ("Frozen MiniLM (256-tok, GB)", s_f256),
            ("Frozen MiniLM (chunked, GB)", s_fchk),
            ("Trained DualTrack-FT (GB)", s_ft),
            ("Hybrid RRF (BM25+FT, GB)", s_hyb),
        ):
            order = elig_gb[np.argsort(-sc)]
            b1b_gb_methods[name].append([1 if gb_regimes[j] == q_reg else 0 for j in order])

        # Source Swap (Proposal Ablation 3): Time-Gated Historical Beige Books (outcome_end_date < q)
        elig_bb = np.where((bb_pub_dt < q_dt) & (bb_out_dt < q_dt))[0]
        b1b_bb_pos.append(sum(1 for j in elig_bb if bb_regimes[j] == q_reg))

        sb_bm25 = bm25_bb.score_all(str(bb_df.loc[i, "text"]))[elig_bb]
        sb_f256 = (bb_frozen_256[elig_bb] @ bb_frozen_256[i])
        sb_ft = (bb_ft_chk[elig_bb] @ bb_ft_chk[i])
        for name, sc in (
            ("BM25 (sparse, BB-swap)", sb_bm25),
            ("Frozen MiniLM (256-tok, BB-swap)", sb_f256),
            ("Trained DualTrack-FT (BB-swap)", sb_ft),
        ):
            order = elig_bb[np.argsort(-sc)]
            b1b_bb_methods[name].append([1 if bb_regimes[j] == q_reg else 0 for j in order])

    b1b_gb_metrics = {
        name: compute_ranking_metrics(rels, b1b_gb_pos, ks=(1, 3, 5))
        for name, rels in b1b_gb_methods.items()
    }
    b1b_bb_metrics = {
        name: compute_ranking_metrics(rels, b1b_bb_pos, ks=(1, 3, 5))
        for name, rels in b1b_bb_methods.items()
    }
    b1b_paired = {
        "GB_DualTrackFT_minus_Frozen256": {
            m: paired_retrieval_bootstrap(
                b1b_gb_metrics["Trained DualTrack-FT (GB)"]["per_query"][m],
                b1b_gb_metrics["Frozen MiniLM (256-tok, GB)"]["per_query"][m],
            )
            for m in ("precision@3", "ndcg@3", "mrr", "hit@3")
        },
        "GB_DualTrackFT_minus_BM25": {
            m: paired_retrieval_bootstrap(
                b1b_gb_metrics["Trained DualTrack-FT (GB)"]["per_query"][m],
                b1b_gb_metrics["BM25 (sparse, GB)"]["per_query"][m],
            )
            for m in ("precision@3", "ndcg@3", "mrr", "hit@3")
        },
        "BBswap_DualTrackFT_minus_GB_DualTrackFT": {
            m: paired_retrieval_bootstrap(
                b1b_bb_metrics["Trained DualTrack-FT (BB-swap)"]["per_query"][m],
                b1b_gb_metrics["Trained DualTrack-FT (GB)"]["per_query"][m],
            )
            for m in ("precision@3", "ndcg@3", "mrr", "hit@3")
        },
        "BBswap_BM25_minus_GB_BM25": {
            m: paired_retrieval_bootstrap(
                b1b_bb_metrics["BM25 (sparse, BB-swap)"]["per_query"][m],
                b1b_gb_metrics["BM25 (sparse, GB)"]["per_query"][m],
            )
            for m in ("precision@3", "ndcg@3", "mrr", "hit@3")
        },
        "BBswap_BM25_minus_GB_Frozen256": {
            m: paired_retrieval_bootstrap(
                b1b_bb_metrics["BM25 (sparse, BB-swap)"]["per_query"][m],
                b1b_gb_metrics["Frozen MiniLM (256-tok, GB)"]["per_query"][m],
            )
            for m in ("precision@3", "ndcg@3", "mrr", "hit@3")
        },
    }

    # Strip per_query arrays before saving compact JSON
    def _clean(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: {mk: mv for mk, mv in v.items() if mk != "per_query"} for k, v in d.items()}

    results = {
        "metadata": {
            "cleaning_version": CLEANING_VERSION,
            "coverage_window": COVERAGE_WINDOW_ID,
            "run_env": get_run_env(),
            "device": device,
            "n_greenbooks": int(len(gb_df)),
            "n_beigebooks": int(len(bb_df)),
        },
        "train_meta": train_meta,
        "benchmark_1a_fomc_alignment_dev2018_2020": {
            "description": f"Given unseen 2018-2020 Beige Book (n={len(dev_idx)}), retrieve its exact contemporaneous FOMC Greenbook among all {len(gb_df)} Greenbooks/Tealbooks.",
            "pool_size": int(len(gb_df)),
            "systems": _clean(b1a_metrics),
            "paired": b1a_paired,
        },
        "benchmark_1b_timegated_macro_regime_test2021_2025": {
            "description": f"Given held-out 2021-2025 Beige Book (n={len(test_idx)}) under strict time gate, retrieve historical documents sharing the observable pre-query monetary policy regime (Hiking/Cutting/Holding).",
            "greenbook_corpus": _clean(b1b_gb_metrics),
            "beigebook_swap_corpus": _clean(b1b_bb_metrics),
            "paired": b1b_paired,
        },
    }

    os.makedirs(os.path.dirname(RETRIEVAL_RESULTS_JSON), exist_ok=True)
    with open(RETRIEVAL_RESULTS_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(f"\n=== BENCHMARK 1A: CROSS-DOCUMENT FOMC ALIGNMENT (Unseen 2018-2020, n={len(dev_idx)}, pool={len(gb_df)} GBs) ===")
    for name, m in _clean(b1a_metrics).items():
        print(f"  {name:34s} | R@1={m['recall@1']:.3f} | R@3={m['recall@3']:.3f} | R@5={m['recall@5']:.3f} | R@10={m['recall@10']:.3f} | MRR={m['mrr']:.3f} [{m['mrr_ci95'][0]:.3f}, {m['mrr_ci95'][1]:.3f}]")
    for pname, pv in b1a_paired.items():
        print(f"  Paired {pname:28s}: MRR diff={pv['mrr']['diff']:+.3f} [{pv['mrr']['diff_ci95'][0]:+.3f}, {pv['mrr']['diff_ci95'][1]:+.3f}] (p={pv['mrr']['p_value']:.4f}) | R@3 diff={pv['recall@3']['diff']:+.3f} (p={pv['recall@3']['p_value']:.4f})")

    print("\n=== BENCHMARK 1B: TIME-GATED MACRO-REGIME RETRIEVAL (Held-out Test 2021-2025, n=40) ===")
    for name, m in _clean(b1b_gb_metrics).items():
        print(f"  {name:34s} | P@3={m['precision@3']:.3f} [{m['precision@3_ci95'][0]:.3f}, {m['precision@3_ci95'][1]:.3f}] | Hit@3={m['hit@3']:.3f} | nDCG@3={m['ndcg@3']:.3f} | MRR={m['mrr']:.3f}")
    print("  --- Source Swap (Time-Gated Historical Beige Books, No 5-Year Embargo) ---")
    for name, m in _clean(b1b_bb_metrics).items():
        print(f"  {name:34s} | P@3={m['precision@3']:.3f} [{m['precision@3_ci95'][0]:.3f}, {m['precision@3_ci95'][1]:.3f}] | Hit@3={m['hit@3']:.3f} | nDCG@3={m['ndcg@3']:.3f} | MRR={m['mrr']:.3f}")
    for pname, pv in b1b_paired.items():
        print(f"  Paired {pname:36s}: P@3 diff={pv['precision@3']['diff']:+.3f} [{pv['precision@3']['diff_ci95'][0]:+.3f}, {pv['precision@3']['diff_ci95'][1]:+.3f}] (p={pv['precision@3']['p_value']:.4f}) | nDCG@3 diff={pv['ndcg@3']['diff']:+.3f} (p={pv['ndcg@3']['p_value']:.4f})")

    return results


def main() -> None:
    df = load_v1_compat(PROCESSED_V1_CSV)
    evaluate_all_retrievers(df, force_retrain=True)


if __name__ == "__main__":
    main()
