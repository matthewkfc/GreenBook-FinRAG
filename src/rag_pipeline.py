"""
src/rag_pipeline.py
Core Time-Gated RAG Pipeline for GreenBook-FinRAG.

Enforces TA Rules:
1. Gated strictly by public_release_date < query_date (never meeting_date).
2. Zero look-ahead bias on market outcomes: outcome_end_date < query_date.
3. Standardized prompt template instructing Llama 3 to output strict JSON citing retrieved Greenbooks.
"""

from typing import Dict, List, Optional
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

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

        self.embedder = SentenceTransformer(model_name)
        self.embeddings = self._encode_texts(self.gb_df["text"].tolist())
        self.dimension = self.embeddings.shape[1]

        # Build master FAISS IndexFlatL2 over all Greenbooks (used directly by leakage diagnostic)
        self.master_index = faiss.IndexFlatL2(self.dimension)
        self.master_index.add(self.embeddings)

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        vecs = self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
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
    dataset_path: str = "data/processed_dataset.csv",
    rag_engine: Optional[TimeGatedGreenBookRAG] = None,
) -> pd.DataFrame:
    """
    Standalone functional entry point required by project architecture.
    """
    if rag_engine is None:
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
                f"5d_SPY_Outcome: {row['target_label']}\n"
                f"Excerpt: {row['text']}"
            )
        context_block = "\n\n".join(chunks)

    return PROMPT_TEMPLATE.format(
        query_date=query_date,
        retrieved_context_block=context_block,
        beige_book_text=beige_book_text,
    )
