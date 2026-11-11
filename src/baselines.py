"""
src/baselines.py
Baseline Models Stub for Charles.

TA Rules to Enforce When Implementing:
- Rule 4: Predict ternary labels ('Up', 'Down', 'Flat') for SPY 5-day horizon.
- Rule 2: Majority and Historical baselines must only use training history strictly prior to query_date.
"""

import pandas as pd


def run_majority(df: pd.DataFrame):
    """
    Charles: Implement expanding-window Majority Class baseline using only prior outcomes
    where outcome_end_date < query_date.
    """
    pass


def run_historical(df: pd.DataFrame):
    """
    Charles: Implement Historical Return Momentum/Mean-Reversion baseline using `hist_return`
    (past 5-day return prior to public_release_date).
    """
    pass


def run_finbert(df: pd.DataFrame):
    """
    Charles: Implement zero-shot/fine-tuned FinBERT sentiment classification baseline
    (ProsusAI/finbert) mapped to ('Up', 'Down', 'Flat').
    """
    pass
