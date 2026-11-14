"""
src/baselines.py
Non-RAG baselines for GreenBook-FinRAG (owner: Charles).

Every baseline predicts one ternary label ('Up', 'Down', 'Flat') per Beige Book and
returns a pd.Series indexed by Beige Book doc_id, in the same row order as
df[df["source"] == "BeigeBook"]. That means `.tolist()` lines up with the y_true
list that main.py builds.

TA rules enforced:
- Rule 4: same ternary labels and +/-1% thresholds as target_label (imported from
  src.data_ingestion so the two can never drift apart).
- Rule 2: Majority only counts outcomes whose window has closed
  (outcome_end_date < query_date). Historical only reads hist_return, which ends at
  the release-day close, before the T+1 Open entry.
"""

import re
import sys
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data_ingestion import DOWN_THRESHOLD, UP_THRESHOLD

LABELS = ("Up", "Down", "Flat")
FINBERT_MODEL_NAME = "ProsusAI/finbert"
FINBERT_TO_LABEL = {"positive": "Up", "negative": "Down", "neutral": "Flat"}

RETRIEVED_DOC_COLUMNS = [
    "doc_id",
    "text",
    "meeting_date",
    "public_release_date",
    "outcome_end_date",
    "target_label",
    "hist_return",
    "l2_distance",
]


def _beige_books(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["source"] == "BeigeBook"].copy().reset_index(drop=True)


def _as_series(bb: pd.DataFrame, predictions: List[str], name: str) -> pd.Series:
    return pd.Series(predictions, index=pd.Index(bb["doc_id"], name="doc_id"), name=name)


def label_from_return(ret: float) -> str:
    """Maps a return to the project's ternary label: Up > +1%, Down < -1%, else Flat."""
    if ret > UP_THRESHOLD:
        return "Up"
    if ret < DOWN_THRESHOLD:
        return "Down"
    return "Flat"


def run_majority(df: pd.DataFrame, default: str = "Up") -> pd.Series:
    """
    Expanding-window Majority Class baseline.

    For each Beige Book released on query_date, predicts the most frequent target_label
    among all rows in df (Greenbook and Beige Book alike) whose 5-day outcome window
    closed strictly before query_date. Greenbook rows count because their labels are
    ordinary SPY 5-day windows too, which keeps the history from being nearly empty for
    the first Beige Books. Ties break in LABELS order (Up, Down, Flat). `default` is used
    only when no outcome has closed yet.
    """
    bb = _beige_books(df)
    end_dates = pd.to_datetime(df["outcome_end_date"])
    labels = df["target_label"]

    predictions = []
    for query_date in pd.to_datetime(bb["public_release_date"]):
        counts = labels[end_dates < query_date].value_counts()
        if counts.empty:
            predictions.append(default)
        else:
            predictions.append(max(LABELS, key=lambda lbl: counts.get(lbl, 0)))
    return _as_series(bb, predictions, "majority")


def run_historical(df: pd.DataFrame, mode: str = "momentum") -> pd.Series:
    """
    Historical Return baseline built on hist_return, the SPY close-to-close return over
    the 5 trading days ending on public_release_date (known before the T+1 Open entry).

    mode="momentum": the next 5 days repeat the last 5 days' direction.
    mode="reversal": the next 5 days reverse it (mean reversion).
    The same +/-1% thresholds turn the signal into Up/Down/Flat.
    """
    if mode not in ("momentum", "reversal"):
        raise ValueError(f"mode must be 'momentum' or 'reversal', got {mode!r}")
    bb = _beige_books(df)
    signal = bb["hist_return"].astype(float)
    if mode == "reversal":
        signal = -signal
    return _as_series(bb, [label_from_return(r) for r in signal], f"historical_{mode}")


def run_constant(df: pd.DataFrame, label: str = "Up") -> pd.Series:
    """
    Constant-label reference. With label="Up" this is long SPY after every Beige Book,
    the buy-and-hold benchmark for Sharpe, since the expanding Majority can end up
    always 'Flat' and never trade.
    """
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}, got {label!r}")
    bb = _beige_books(df)
    return _as_series(bb, [label] * len(bb), f"always_{label.lower()}")


def _split_sentences(text: str, min_chars: int = 20) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", str(text))
    sentences = [s.strip() for s in sentences if len(s.strip()) >= min_chars]
    return sentences or [str(text)]


def run_finbert(
    df: pd.DataFrame,
    model_name: str = FINBERT_MODEL_NAME,
    batch_size: int = 16,
    return_probs: bool = False,
):
    """
    Zero-shot FinBERT (ProsusAI/finbert) sentiment baseline.

    FinBERT was trained on single sentences (Financial PhraseBank), so each Beige Book is
    split into sentences, every sentence is scored, and the class probabilities are
    averaged over the document. The argmax class maps positive -> Up, negative -> Down,
    neutral -> Flat. No threshold is tuned, so nothing is fitted on test outcomes.

    Returns a pd.Series of labels, or, with return_probs=True, a DataFrame that adds the
    averaged p_positive / p_negative / p_neutral per document for error analysis.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    bb = _beige_books(df)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()

    id2label = {int(i): str(lbl).lower() for i, lbl in model.config.id2label.items()}
    class_names = [id2label[i] for i in range(len(id2label))]
    if set(class_names) != set(FINBERT_TO_LABEL):
        raise ValueError(f"Unexpected FinBERT label set: {class_names}")

    # On macOS, faiss-cpu and torch each ship their own OpenMP runtime; once faiss is
    # loaded (as in main.py), multi-threaded torch inference segfaults (exit 139).
    # Single-threaded inference avoids it; the thread count is restored afterwards.
    prev_threads = torch.get_num_threads()
    if "faiss" in sys.modules:
        torch.set_num_threads(1)

    doc_probs = []
    try:
        for text in bb["text"]:
            sentences = _split_sentences(text)
            batches = []
            for start in range(0, len(sentences), batch_size):
                enc = tokenizer(
                    sentences[start : start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device)
                with torch.no_grad():
                    logits = model(**enc).logits
                batches.append(torch.softmax(logits, dim=-1).cpu().numpy())
            doc_probs.append(np.vstack(batches).mean(axis=0))
    finally:
        torch.set_num_threads(prev_threads)

    probs = np.vstack(doc_probs)
    predictions = [FINBERT_TO_LABEL[class_names[i]] for i in probs.argmax(axis=1)]
    labels = _as_series(bb, predictions, "finbert")
    if not return_probs:
        return labels

    out = labels.to_frame()
    for j, name in enumerate(class_names):
        out[f"p_{name}"] = probs[:, j]
    return out


def run_no_rag_llm(
    df: pd.DataFrame,
    predict_fn: Optional[Callable[..., Dict[str, str]]] = None,
) -> pd.Series:
    """
    No-RAG LLM ablation: the same LLM call as the full system, but with an empty
    retrieved_docs table, so the only difference from FinRAG is retrieval.

    predict_fn defaults to Cyril's src.llm_prompting.generate_prediction and is called as
    predict_fn(beige_book_text=..., retrieved_docs=<empty DataFrame>, query_date=<Beige Book
    public_release_date>). Replies whose "prediction" is not Up/Down/Flat are counted,
    reported, and mapped to Flat (no trade).
    """
    if predict_fn is None:
        from src.llm_prompting import generate_prediction as predict_fn

    bb = _beige_books(df)
    empty_docs = pd.DataFrame(columns=RETRIEVED_DOC_COLUMNS)

    predictions, invalid = [], 0
    for _, row in bb.iterrows():
        out = predict_fn(
            beige_book_text=str(row["text"]),
            retrieved_docs=empty_docs,
            query_date=str(row["public_release_date"]),
        )
        pred = str(out.get("prediction", "")).strip().capitalize()
        if pred not in LABELS:
            invalid += 1
            pred = "Flat"
        predictions.append(pred)
    if invalid:
        print(f"[WARN] No-RAG LLM returned {invalid}/{len(bb)} invalid predictions; mapped to Flat.")
    return _as_series(bb, predictions, "no_rag_llm")
