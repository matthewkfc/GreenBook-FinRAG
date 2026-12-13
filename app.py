"""Interactive Gradio demo for the time-gated GreenBook-FinRAG pipeline."""

from functools import lru_cache
import os
from typing import TYPE_CHECKING, Any, Dict, Tuple

import gradio as gr
import ollama
import pandas as pd

from src.data_ingestion import OUTPUT_CSV_PATH, run_ingestion
from src.baselines import fade_label
from src.llm_prompting import generate_prediction

if TYPE_CHECKING:
    from src.rag_pipeline import TimeGatedGreenBookRAG


@lru_cache(maxsize=1)
def load_engine() -> Tuple["TimeGatedGreenBookRAG", pd.DataFrame]:
    """Load the verified dataset and construct the retrieval engine once."""
    from src.rag_pipeline import TimeGatedGreenBookRAG

    if os.path.exists(OUTPUT_CSV_PATH):
        dataset = pd.read_csv(OUTPUT_CSV_PATH)
    else:
        dataset = run_ingestion(try_live_scrape=True)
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
    traded = fade_label(stated)
    hit_or_miss = "HIT" if traded == actual_label else "MISS"
    return (
        f"{heading} stated: {stated}\n"
        f"{heading} traded (fade Up/Down, Flat unchanged): {traded}\n"
        f"Actual 5-day outcome: {actual_label}\n"
        f"Actual 5-day SPY return: {actual_return}\n"
        f"Result on the traded label: {hit_or_miss}\n\n"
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
    except (
        ConnectionError,
        ValueError,
        RuntimeError,
        ollama.RequestError,
        ollama.ResponseError,
    ) as exc:
        raise gr.Error(
            f"LLM request failed: {exc}. Start Ollama with `ollama serve` and "
            f"ensure `ollama pull llama3` has completed."
        ) from exc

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
            "Select a full Beige Book release and inspect strictly time-gated Greenbook context."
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
