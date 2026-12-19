"""
src/rag_pipeline.py
Core Time-Gated RAG Pipeline for GreenBook-FinRAG (Matthew Cheng).

Enforces TA Rules:
1. Gated strictly by public_release_date < query_date (never meeting_date).
2. Zero look-ahead bias on market outcomes: outcome_end_date < query_date.
3. Standardized prompt template instructing Llama 3 to output strict JSON citing retrieved Greenbooks.
"""

from typing import Any, Dict, List, Optional
import os
import sys
import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.runtime import resolve_device

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

PROMPT_TEMPLATE = """You are a senior quantitative macroeconomic strategist analyzing Federal Reserve communications.

### TASK
Using ONLY the historical Federal Reserve Greenbook context retrieved below (all publicly released and with market outcomes fully realized prior to the query date {query_date}), interpret the newly released Federal Reserve Beige Book and predict the 5-trading-day forward direction of the SPY ETF (entering at next-day Open).

### LABEL DEFINITIONS (5-Day Forward SPY Return, Next-Day Open Entry)
- "Up": 5-day forward SPY return is strictly greater than +1.0%
- "Down": 5-day forward SPY return is strictly less than -1.0%
- "Flat": 5-day forward SPY return is between -1.0% and +1.0% inclusive

### HISTORICAL GREENBOOK CONTEXT (TIME-GATED PRIOR TO {query_date})
{retrieved_context_block}

### CURRENT BEIGE BOOK RELEASE (RELEASE DATE: {query_date})
{beige_book_text}

### OUTPUT FORMAT REQUIREMENTS
Respond with ONLY a valid JSON object matching this exact schema (no markdown code fences, no extra keys):
{{
  "prediction": "Up" | "Down" | "Flat",
  "rationale": "Concise macroeconomic justification explicitly citing at least one retrieved Greenbook doc_id, its public_release_date, and how its historical SPY regime informs the current Beige Book outlook."
}}
"""


class TimeGatedGreenBookRAG:
    """
    FAISS L2 vector store over Federal Reserve Greenbooks with strict temporal gating.
    """

    def __init__(self, df: pd.DataFrame, model_name: str = EMBEDDING_MODEL_NAME):
        # Index only Greenbook documents as the historical retrieval knowledge base
        self.gb_df = df[df["source"] == "Greenbook"].copy().reset_index(drop=True)
        if self.gb_df.empty:
            raise ValueError("No Greenbook documents found in dataset to build FAISS index.")

        self.gb_df["meeting_date_dt"] = pd.to_datetime(self.gb_df["meeting_date"])
        self.gb_df["public_release_date_dt"] = pd.to_datetime(self.gb_df["public_release_date"])
        self.gb_df["outcome_end_date_dt"] = pd.to_datetime(self.gb_df["outcome_end_date"])

        self.embedder = SentenceTransformer(model_name, device=resolve_device())
        self.embeddings = self._encode_texts(self.gb_df["text"].tolist())
        self.dimension = self.embeddings.shape[1]

        # Build master FAISS IndexFlatL2 over all Greenbooks (used directly by leakage diagnostic)
        self.master_index = faiss.IndexFlatL2(self.dimension)
        self.master_index.add(self.embeddings)

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        prev_threads = torch.get_num_threads()
        if sys.platform == "darwin" and "faiss" in sys.modules:
            torch.set_num_threads(1)
        try:
            vecs = self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        finally:
            torch.set_num_threads(prev_threads)
        return np.ascontiguousarray(vecs, dtype=np.float32)

    def retrieve_context(self, query_date: str, query_text: str, k: int = 3) -> pd.DataFrame:
        """
        TIME-GATED RETRIEVAL (TA Rules 1 & 2):
        Strictly filters Greenbooks to ONLY those satisfying BOTH:
          1. public_release_date < query_date
          2. outcome_end_date < query_date
        Builds a temporary gated FAISS IndexFlatL2 over eligible vectors and returns top-k matches.
        """
        q_dt = pd.to_datetime(query_date)

        # Strict temporal filter
        eligible_mask = (self.gb_df["public_release_date_dt"] < q_dt) & (
            self.gb_df["outcome_end_date_dt"] < q_dt
        )
        eligible_df = self.gb_df[eligible_mask].copy().reset_index(drop=True)

        if eligible_df.empty:
            return pd.DataFrame(
                columns=[
                    "doc_id",
                    "text",
                    "meeting_date",
                    "public_release_date",
                    "outcome_end_date",
                    "target_label",
                    "hist_return",
                    "l2_distance",
                ]
            )

        eligible_indices = self.gb_df.index[eligible_mask].to_numpy()
        eligible_embeddings = self.embeddings[eligible_indices]

        gated_index = faiss.IndexFlatL2(self.dimension)
        gated_index.add(eligible_embeddings)

        query_vec = self._encode_texts([query_text])
        top_k = min(k, len(eligible_df))
        distances, indices = gated_index.search(query_vec, top_k)

        results = eligible_df.iloc[indices[0]].copy().reset_index(drop=True)
        results["l2_distance"] = distances[0].tolist()
        return results


def retrieve_context(
    query_date: str,
    query_text: str,
    k: int = 3,
    dataset_path: str = "data/processed/v1/processed_dataset.csv",
    rag_engine: Optional[TimeGatedGreenBookRAG] = None,
) -> pd.DataFrame:
    """
    Standalone functional entry point required by project architecture.
    """
    if rag_engine is None:
        from src.data_cleaning import PROCESSED_V1_CSV, load_v1_compat

        if dataset_path == PROCESSED_V1_CSV or dataset_path.endswith("v1/processed_dataset.csv"):
            df = load_v1_compat(dataset_path)
        else:
            df = pd.read_csv(dataset_path)
        rag_engine = TimeGatedGreenBookRAG(df)
    return rag_engine.retrieve_context(query_date=query_date, query_text=query_text, k=k)


def format_prompt_for_llm(
    query_date: str, beige_book_text: str, retrieved_docs: pd.DataFrame
) -> str:
    """
    Formats retrieved time-gated Greenbook documents and the target Beige Book into PROMPT_TEMPLATE.
    Ready for Cyril's generate_prediction() function in src/llm_prompting.py.
    """
    if retrieved_docs.empty:
        context_block = "No eligible historical Greenbooks available prior to query_date."
    else:
        chunks = []
        for idx, row in retrieved_docs.iterrows():
            chunks.append(
                f"[{idx + 1}] doc_id: {row['doc_id']} | "
                f"meeting_date: {row['meeting_date']} | "
                f"public_release_date: {row['public_release_date']} | "
                f"outcome_end_date: {row['outcome_end_date']} | "
                f"5d_SPY_Outcome: {row['target_label']} "
                f"(SPY T+1 Open to T+6 Open after public_release_date, not after meeting_date)\n"
                f"Excerpt: {row['text']}"
            )
        context_block = "\n\n".join(chunks)

    return PROMPT_TEMPLATE.format(
        query_date=query_date,
        retrieved_context_block=context_block,
        beige_book_text=beige_book_text,
    )


def extract_corpus_glossary(df: pd.DataFrame, top_n: int = 25) -> Dict[str, Any]:
    """
    Extracts clean unigram/bigram macroeconomic dictionaries, TF-IDF domain terms,
    and shared vocabulary overlap across Federal Reserve Greenbooks and Beige Books
    for downstream lexical, dictionary, and glossary analysis.
    """
    gb_texts = df[df["source"] == "Greenbook"]["text"].astype(str).tolist()
    bb_texts = df[df["source"] == "BeigeBook"]["text"].astype(str).tolist()

    token_pattern = r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b"

    uni_gb = CountVectorizer(stop_words="english", token_pattern=token_pattern)
    uni_bb = CountVectorizer(stop_words="english", token_pattern=token_pattern)
    uni_gb.fit(gb_texts)
    uni_bb.fit(bb_texts)

    gb_vocab = set(uni_gb.vocabulary_.keys())
    bb_vocab = set(uni_bb.vocabulary_.keys())
    shared_vocab = sorted(gb_vocab & bb_vocab)

    bigram_vec = TfidfVectorizer(
        stop_words="english",
        ngram_range=(2, 2),
        token_pattern=token_pattern,
        min_df=2,
    )
    gb_tfidf = bigram_vec.fit_transform(gb_texts)
    gb_terms = np.array(bigram_vec.get_feature_names_out())
    gb_scores = np.asarray(gb_tfidf.mean(axis=0)).ravel()
    top_gb_bigrams = gb_terms[np.argsort(gb_scores)[::-1][:top_n]].tolist()

    bb_bigram_vec = TfidfVectorizer(
        stop_words="english",
        ngram_range=(2, 2),
        token_pattern=token_pattern,
        min_df=2,
    )
    bb_tfidf = bb_bigram_vec.fit_transform(bb_texts)
    bb_terms = np.array(bb_bigram_vec.get_feature_names_out())
    bb_scores = np.asarray(bb_tfidf.mean(axis=0)).ravel()
    top_bb_bigrams = bb_terms[np.argsort(bb_scores)[::-1][:top_n]].tolist()

    return {
        "greenbook_unique_terms": len(gb_vocab),
        "beigebook_unique_terms": len(bb_vocab),
        "shared_macro_terms_count": len(shared_vocab),
        "beigebook_coverage_in_greenbook_pct": round(
            len(shared_vocab) / max(len(bb_vocab), 1) * 100.0, 2
        ),
        "top_greenbook_bigrams": top_gb_bigrams,
        "top_beigebook_bigrams": top_bb_bigrams,
        "sample_shared_terms": shared_vocab[:top_n],
    }
