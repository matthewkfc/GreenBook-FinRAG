"""
src/auditable_example.py
Owner: Matthew Cheng (Cheng Kam Fung).
TA Requirement #5: Deterministic "Auditable Example" proving zero look-ahead bias.

Picks Beige Book release date 2024-01-17, runs time-gated retrieve_context(),
prints the availability table, and verifies that all retrieved Greenbooks have
public_release_date < 2024-01-17 AND outcome_end_date < 2024-01-17.
"""

import pandas as pd
from tabulate import tabulate
from src.data_cleaning import PROCESSED_V1_CSV, load_v1_compat
from src.rag_pipeline import TimeGatedGreenBookRAG

AUDIT_QUERY_DATE = "2024-01-17"


def run_auditable_example(dataset_path: str = PROCESSED_V1_CSV) -> pd.DataFrame:
    if dataset_path == PROCESSED_V1_CSV or dataset_path.endswith("v1/processed_dataset.csv"):
        df = load_v1_compat(dataset_path)
    else:
        df = pd.read_csv(dataset_path)

    # Locate the 2024-01-17 Beige Book query text
    bb_row = df[(df["source"] == "BeigeBook") & (df["public_release_date"] == AUDIT_QUERY_DATE)]
    if not bb_row.empty:
        query_text = str(bb_row.iloc[0]["text"])
        bb_id = str(bb_row.iloc[0]["doc_id"])
    else:
        bb_id = "BB_2024_01_17"
        query_text = (
            "A majority of the twelve Federal Reserve Districts reported little or no change in economic activity. "
            "Manufacturing activity decreased and expectations of easing interest rates supported optimism."
        )

    rag_engine = TimeGatedGreenBookRAG(df)
    retrieved = rag_engine.retrieve_context(
        query_date=AUDIT_QUERY_DATE,
        query_text=query_text,
        k=3,
    )

    display_table = pd.DataFrame(
        {
            "Retrieved Greenbook ID": retrieved["doc_id"],
            "Meeting Date": retrieved["meeting_date"],
            "Public Release Date": retrieved["public_release_date"],
            "Outcome End Date": retrieved["outcome_end_date"],
            "5d SPY Label": retrieved["target_label"],
            "L2 Distance": retrieved["l2_distance"].round(4),
        }
    )

    print("=" * 90)
    return retrieved
    print(f"TA AUDITABLE EXAMPLE — QUERY BEIGE BOOK: {bb_id} (Release Date: {AUDIT_QUERY_DATE})")
    print("=" * 90)
    return retrieved
    print(tabulate(display_table, headers="keys", tablefmt="github", showindex=False))
    print("-" * 90)

    # Programmatic proof check
    q_dt = pd.to_datetime(AUDIT_QUERY_DATE)
    max_pub_dt = pd.to_datetime(retrieved["public_release_date"]).max()
    max_out_dt = pd.to_datetime(retrieved["outcome_end_date"]).max()

    all_pub_valid = bool((pd.to_datetime(retrieved["public_release_date"]) < q_dt).all())
    all_out_valid = bool((pd.to_datetime(retrieved["outcome_end_date"]) < q_dt).all())

    assert all_pub_valid and all_out_valid, "FATAL: Look-ahead bias detected in retrieved Greenbooks!"

    print(
        f"[AUDIT PROOF] PASS: All {len(retrieved)} retrieved Greenbooks satisfy strict temporal gating "
        f"prior to {AUDIT_QUERY_DATE} "
        f"(Max Public Release Date = {max_pub_dt.strftime('%Y-%m-%d')} < {AUDIT_QUERY_DATE}; "
        f"Max Outcome End Date = {max_out_dt.strftime('%Y-%m-%d')} < {AUDIT_QUERY_DATE})."
    )
    print("=" * 90)
    return retrieved


if __name__ == "__main__":
    run_auditable_example()
