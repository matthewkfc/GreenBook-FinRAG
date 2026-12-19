"""Interactive Gradio demo for the time-gated GreenBook-FinRAG pipeline (Cyril Cheng)."""

from functools import lru_cache
import os
from typing import TYPE_CHECKING, Any, Dict, Tuple

import gradio as gr
import pandas as pd

from src.data_cleaning import PROCESSED_V1_CSV, load_v1_compat
from src.baselines import fade_label
from src.llm_prompting import generate_prediction
from src.runtime import get_run_env

if TYPE_CHECKING:
    from src.rag_pipeline import TimeGatedGreenBookRAG


@lru_cache(maxsize=1)
def load_engine() -> Tuple["TimeGatedGreenBookRAG", pd.DataFrame]:
    """Load the verified dataset and construct the retrieval engine once."""
    from src.rag_pipeline import TimeGatedGreenBookRAG

    if os.path.exists(PROCESSED_V1_CSV):
        dataset = load_v1_compat(PROCESSED_V1_CSV)
    else:
        from src.data_ingestion import OUTPUT_CSV_PATH

        dataset = pd.read_csv(OUTPUT_CSV_PATH)
    return TimeGatedGreenBookRAG(dataset), dataset


def _beige_book_choices(dataset: pd.DataFrame) -> list[str]:
    beige_books = dataset[dataset["source"] == "BeigeBook"]
    return [
        f"{row.doc_id} | {row.public_release_date}"
        for row in beige_books.itertuples()
    ]


def _selected_beige_book(dataset: pd.DataFrame, selection: str) -> pd.Series:
    doc_id = selection.split(" | ", 1)[0]
    matches = dataset[(dataset["source"] == "BeigeBook") & (dataset["doc_id"] == doc_id)]
    if matches.empty:
        raise ValueError("Selected Beige Book was not found in the processed dataset.")
    return matches.iloc[0]


def _format_prediction(
    label: str,
    prediction: Dict[str, str],
    actual_label: str,
    actual_return: Any,
    prefix: str = "",
) -> str:
    heading = f"{prefix}{label}" if prefix else label
    stated = prediction["prediction"]
    hit_or_miss = "HIT" if stated == actual_label else "MISS"
    return (
        f"{heading}: {stated}\n"
        f"Actual 5-day outcome: {actual_label}\n"
        f"Actual 5-day SPY return: {actual_return}\n"
        f"Result on the stated label: {hit_or_miss}\n"
        f"Exploratory reversal (not a submitted result): {fade_label(stated)}\n\n"
        f"Rationale:\n{prediction['rationale']}"
    )


def predict(
    selection: str,
    compare_no_rag: bool,
) -> Tuple[str, pd.DataFrame, str]:
    """Run FinRAG, optionally compare it with the No-RAG LLM baseline."""
    if not selection:
        raise gr.Error("Select a Beige Book release.")

    try:
        _, dataset = load_engine()
        beige_book = _selected_beige_book(dataset, selection)
    except (OSError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc

    query_date = str(beige_book["public_release_date"])
    beige_book_text = str(beige_book["text"])
    try:
        parsed_date = pd.Timestamp(query_date).strftime("%Y-%m-%d")
    except (TypeError, ValueError) as exc:
        raise gr.Error("The release date must use YYYY-MM-DD format.") from exc

    engine, _ = load_engine()
    retrieved = engine.retrieve_context(
        query_date=parsed_date,
        query_text=beige_book_text.strip(),
        k=3,
    )
    try:
        prediction = generate_prediction(
            beige_book_text=beige_book_text,
            retrieved_docs=retrieved,
            query_date=parsed_date,
        )
        no_rag_prediction = (
            generate_prediction(
                beige_book_text=beige_book_text,
                retrieved_docs=pd.DataFrame(),
                query_date=parsed_date,
            )
            if compare_no_rag
            else None
        )
    except Exception as exc:
        hint = (
            "Check LLM_API_BASE / LLM_API_KEY for RUN_ENV=cloud."
            if get_run_env() == "cloud"
            else "Start local Ollama with `ollama serve` (RUN_ENV=local) and pull the configured model."
        )
        raise gr.Error(f"LLM request failed: {exc}. {hint}") from exc

    context_columns = [
        column
        for column in [
            "doc_id",
            "meeting_date",
            "public_release_date",
            "outcome_end_date",
            "target_label",
            "l2_distance",
            "text",
        ]
        if column in retrieved.columns
    ]
    context = retrieved[context_columns]
    if "text" in context:
        context = context.copy()
        context["text"] = context["text"].astype(str).str.slice(0, 300) + "..."

    actual_label = str(beige_book.get("target_label", "Unavailable"))
    actual_return = beige_book.get("forward_5d_return", "Unavailable")
    result = _format_prediction(
        "FinRAG",
        prediction,
        actual_label=actual_label,
        actual_return=actual_return,
    )
    if no_rag_prediction is not None:
        result += "\n\n" + _format_prediction(
            "No-RAG",
            no_rag_prediction,
            actual_label=actual_label,
            actual_return=actual_return,
        )

    eligible_count = int(
        (
            (pd.to_datetime(dataset.loc[dataset["source"] == "Greenbook", "public_release_date"]) < pd.Timestamp(parsed_date))
            & (pd.to_datetime(dataset.loc[dataset["source"] == "Greenbook", "outcome_end_date"]) < pd.Timestamp(parsed_date))
        ).sum()
    )
    status = (
        f"Retrieved {len(context)} of {eligible_count} eligible Greenbooks. "
        f"Actual outcome: {actual_label}; 5-day return: {actual_return}."
    )
    return result, context, status


def build_demo() -> gr.Blocks:
    """Create the Gradio interface without loading models at import time."""
    _, dataset = load_engine()
    choices = _beige_book_choices(dataset)
    with gr.Blocks(title="GreenBook-FinRAG Demo") as demo:
        gr.Markdown(
            "# GreenBook-FinRAG\n"
            "Hit or miss is scored on the model's **stated** Up/Down/Flat label. "
            "Any reversed Up/Down label is an **exploratory** view and is not the held-out claim. "
            "Retrieval is gated on `public_release_date` and `outcome_end_date`."
        )
        selection = gr.Dropdown(
            label="Beige Book release",
            choices=choices,
            value=choices[0] if choices else None,
        )
        compare_no_rag = gr.Checkbox(label="Compare with No-RAG LLM", value=False)
        run_button = gr.Button("Predict SPY direction", variant="primary")
        prediction = gr.Textbox(label="Prediction and rationale", lines=6)
        retrieved_context = gr.Dataframe(
            label="Time-gated Greenbook context",
            wrap=True,
        )
        status = gr.Markdown()
        run_button.click(
            predict,
            inputs=[selection, compare_no_rag],
            outputs=[prediction, retrieved_context, status],
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
