"""
src/baselines.py
Non-RAG baselines for GreenBook-FinRAG (Huahui Wu).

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

import os
import re
import sys
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data_ingestion import DOWN_THRESHOLD, UP_THRESHOLD

LABELS = ("Up", "Down", "Flat")
# Exploratory-only contrarian execution overlay: flips stated Up/Down labels while leaving
# Flat unchanged. Retained solely for post-hoc / development-frozen exploratory diagnostics;
# the pre-specified submitted system is always the model's stated label.
FADE = {"Up": "Down", "Down": "Up", "Flat": "Flat"}


def fade_label(label: str) -> str:
    """Exploratory contrarian overlay: reverse a stated Up/Down call (Flat unchanged)."""
    try:
        return FADE[str(label)]
    except KeyError as exc:
        raise ValueError(f"Cannot fade label {label!r}; expected one of {LABELS}") from exc
FINBERT_MODEL_NAME = "ProsusAI/finbert"
FINBERT_MODEL_REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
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


def label_from_return(
    ret: float,
    up_threshold: float = UP_THRESHOLD,
    down_threshold: float = DOWN_THRESHOLD,
) -> str:
    """Maps a return to the project's ternary label: Up > up_threshold, Down < down_threshold, else Flat."""
    if ret > up_threshold:
        return "Up"
    if ret < down_threshold:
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


def run_historical(
    df: pd.DataFrame,
    mode: str = "momentum",
    price_basis: str = "close_to_close",
) -> pd.Series:
    """
    Historical Return baseline over the 5 trading sessions ending on or before public_release_date.

    price_basis="open_to_open" uses `hist_return_open_to_open` (Open_T / Open_{T-5} - 1), matching
    the target's open-to-open 5-trading-day return convention (Open_{T+6} / Open_{T+1} - 1) while
    remaining strictly known prior to both the 2:00 PM ET release and T+1 Open entry.
    price_basis="close_to_close" uses `hist_return` (Close_T / Close_{T-5} - 1), which ends at the
    release-day close (strictly before T+1 Open, but a close-to-close rather than open-to-open window).

    mode="momentum": the next 5 days repeat the last 5 days' direction.
    mode="reversal": the next 5 days reverse it (mean reversion).
    The same +/-1% thresholds turn the signal into Up/Down/Flat.
    """
    if mode not in ("momentum", "reversal"):
        raise ValueError(f"mode must be 'momentum' or 'reversal', got {mode!r}")
    if price_basis not in ("close_to_close", "open_to_open"):
        raise ValueError(
            f"price_basis must be 'close_to_close' or 'open_to_open', got {price_basis!r}"
        )
    bb = _beige_books(df)
    col = "hist_return_open_to_open" if price_basis == "open_to_open" else "hist_return"
    if col not in bb.columns:
        raise KeyError(
            f"Column {col!r} missing from dataset; regenerate dataset with src.data_ingestion "
            "or use price_basis='close_to_close'."
        )
    signal = bb[col].astype(float)
    if mode == "reversal":
        signal = -signal
    suffix = "o2o" if price_basis == "open_to_open" else "c2c"
    return _as_series(bb, [label_from_return(r) for r in signal], f"historical_{mode}_{suffix}")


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

    from src.runtime import resolve_device

    bb = _beige_books(df)
    device = resolve_device()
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


def _vote(labels: List[str], default: str) -> str:
    """Most common label; ties go to the label seen first (labels arrive nearest-first)."""
    if not labels:
        return default
    return max(labels, key=lambda lbl: (labels.count(lbl), -labels.index(lbl)))


def _build_rag(df: pd.DataFrame):
    from src.rag_pipeline import TimeGatedGreenBookRAG

    return TimeGatedGreenBookRAG(df)


def run_retrieval_vote(
    df: pd.DataFrame, rag_engine=None, k: int = 3, default: str = "Flat"
) -> pd.Series:
    """
    Retrieval-only baseline (no LLM): predicts the majority target_label of the k
    time-gated Greenbooks that FinRAG retrieves for each Beige Book, with ties going to
    the nearest one. It measures how much signal the retrieved outcomes carry by
    themselves, which tells us whether the LLM should follow them.
    """
    rag_engine = rag_engine or _build_rag(df)
    bb = _beige_books(df)
    predictions = []
    for _, row in bb.iterrows():
        docs = rag_engine.retrieve_context(
            query_date=str(row["public_release_date"]), query_text=str(row["text"]), k=k
        )
        predictions.append(_vote(docs["target_label"].astype(str).tolist(), default))
    return _as_series(bb, predictions, "retrieval_vote")


# ---------------------------------------------------------------------------
# LLM systems: FinRAG and the No-RAG ablation share one code path
# ---------------------------------------------------------------------------

FINRAG = "FinRAG"
NO_RAG = "No-RAG LLM"
LLM_OUTPUT_COLUMNS = [
    "doc_id",
    "query_date",
    "system",
    "prediction",
    "valid",
    "rationale",
    "error",
    "retrieved_ids",
    "retrieved_labels",
    "human_score",
]


def _call_llm(predict_fn, text: str, docs: pd.DataFrame, query_date: str) -> Tuple[str, bool, str, str]:
    """
    One LLM call -> (prediction, valid, rationale, error). A ValueError from predict_fn
    (unparseable JSON, label outside Up/Down/Flat) is recorded as an invalid reply and
    mapped to Flat (no trade). Any other exception, such as Ollama not running or the
    model not pulled, propagates, so a broken setup cannot become 32 silent Flats.
    """
    try:
        out = predict_fn(beige_book_text=text, retrieved_docs=docs, query_date=query_date)
    except ValueError as exc:
        return "Flat", False, "", f"ValueError: {exc}"
    pred = str(out.get("prediction", "")).strip().capitalize()
    rationale = str(out.get("rationale", "") or "").strip()
    if pred not in LABELS:
        return "Flat", False, rationale, f"invalid prediction {out.get('prediction')!r}"
    return pred, True, rationale, ""


def run_llm_system(
    df: pd.DataFrame,
    use_retrieval: bool = True,
    predict_fn: Optional[Callable[..., Dict[str, str]]] = None,
    rag_engine=None,
    k: int = 3,
    out_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Runs the LLM over every Beige Book and returns one row per Beige Book with the
    columns in LLM_OUTPUT_COLUMNS.

    use_retrieval=True is FinRAG: the top-k time-gated Greenbooks go into the prompt.
    use_retrieval=False is the No-RAG ablation: the same call with an empty
    retrieved_docs, so retrieval is the only difference between the two.

    predict_fn defaults to src.llm_prompting.generate_prediction and is called as
    predict_fn(beige_book_text=..., retrieved_docs=..., query_date=<public_release_date>).

    out_path: each row is appended to this CSV as soon as it finishes, and rows already
    in the file for this system are reused, so an interrupted Ollama run resumes where
    it stopped. The empty human_score column is for the 0-2 rationale ratings.
    """
    if predict_fn is None:
        from src.llm_prompting import generate_prediction as predict_fn
    system = FINRAG if use_retrieval else NO_RAG
    if use_retrieval and rag_engine is None:
        rag_engine = _build_rag(df)

    done: Dict[str, dict] = {}
    if out_path and os.path.exists(out_path):
        previous = pd.read_csv(out_path, dtype=str, keep_default_na=False)
        done = {r["doc_id"]: r for r in previous[previous["system"] == system].to_dict("records")}
        if done:
            print(
                f"[RESUME] Reusing {len(done)} {system} rows from {out_path}. "
                "Delete that file first if the prompt, model or k changed."
            )

    bb = _beige_books(df)
    empty_docs = pd.DataFrame(columns=RETRIEVED_DOC_COLUMNS)
    rows = []
    for i, row in bb.iterrows():
        doc_id = str(row["doc_id"])
        if doc_id in done:
            rows.append(done[doc_id])
            continue
        query_date = str(row["public_release_date"])
        docs = (
            rag_engine.retrieve_context(query_date=query_date, query_text=str(row["text"]), k=k)
            if use_retrieval
            else empty_docs
        )
        pred, valid, rationale, error = _call_llm(predict_fn, str(row["text"]), docs, query_date)
        record = {
            "doc_id": doc_id,
            "query_date": query_date,
            "system": system,
            "prediction": pred,
            "valid": valid,
            "rationale": rationale,
            "error": error,
            "retrieved_ids": ";".join(docs["doc_id"].astype(str)),
            "retrieved_labels": ";".join(docs["target_label"].astype(str)),
            "human_score": "",
        }
        rows.append(record)
        if out_path:
            pd.DataFrame([record], columns=LLM_OUTPUT_COLUMNS).to_csv(
                out_path, mode="a", header=not os.path.exists(out_path), index=False
            )
        print(f"[{system} {i + 1}/{len(bb)}] {doc_id} -> {pred}{'' if valid else ' (invalid reply)'}")

    out = pd.DataFrame(rows, columns=LLM_OUTPUT_COLUMNS)
    out["valid"] = out["valid"].astype(str).str.lower().eq("true")
    n_invalid = int((~out["valid"]).sum())
    if n_invalid:
        print(f"[WARN] {system}: {n_invalid}/{len(out)} invalid replies were mapped to Flat.")
    return out


def run_no_rag_llm(
    df: pd.DataFrame,
    predict_fn: Optional[Callable[..., Dict[str, str]]] = None,
) -> pd.Series:
    """
    No-RAG LLM ablation as a Series of labels (same interface as the other baselines).
    See run_llm_system(use_retrieval=False) for the full output with rationales.
    """
    out = run_llm_system(df, use_retrieval=False, predict_fn=predict_fn)
    return pd.Series(
        out["prediction"].tolist(), index=pd.Index(out["doc_id"], name="doc_id"), name="no_rag_llm"
    )
