"""
src/evaluate.py
Evaluation & Trading Simulation Stub for Charles.

TA Rules to Enforce When Implementing:
- Rule 6: Evaluate rationales separately from directional accuracy (see evaluate_rationales stub).
- Rule 7: Trading rules -> Enter at next-day Open (already aligned in forward_5d_return),
  apply 10 bps (0.0010) transaction cost per active position, map predictions:
  'Up' -> +1 (Long), 'Down' -> -1 (Short), 'Flat' -> 0 (Flat).
- Compute Accuracy, Macro-F1, annualized Sharpe Ratio (net of 10 bps), and 95% Bootstrap CI.
"""

from typing import Any, Dict, Sequence


def evaluate_predictions(
    y_true: Sequence[str], y_pred: Sequence[str], returns: Sequence[float]
) -> Dict[str, Any]:
    """
    Charles: Implement directional classification metrics (Accuracy, Macro-F1),
    trading strategy Sharpe Ratio (next-day open entry, 10 bps cost, Long/Short/Flat),
    and paired bootstrap 95% confidence intervals.
    """
    raise NotImplementedError("Charles: implement Accuracy, F1, Sharpe, Bootstrap CI")


def evaluate_rationales(rationales: Sequence[str], retrieved_docs_list: Sequence[Any]) -> Dict[str, Any]:
    """
    TA Rule 6: Evaluate LLM rationales separately from directional prediction accuracy
    (e.g., valid doc_id citation rate, temporal faithfulness, no hallucinated dates).
    """
    raise NotImplementedError("Charles: implement separate rationale evaluation metrics (TA Rule 6)")
