"""Unit, statistical, cloud-portability, and reproducibility tests for GreenBook-FinRAG (v1.0.1).

Covers:
1. Label rule: Up > +1%, Down < -1%, Flat otherwise (including exact boundary checks).
2. Sharpe and 10 bps round-trip cost calculation (by hand, sqrt(8) annualization, rf=0, Flat=NaN).
3. Bootstrap interval, paired difference, Holm-Bonferroni, and Benjamini-Hochberg adjustments.
4. Three-layer rationale evaluation separating citation existence, date compliance, and heuristic.
5. Cloud portability: RUN_ENV=cloud strictly resolves cuda->cpu (never MPS) and disables local Ollama.
6. Frozen 28-year v1.0.1 corpus time gate (0/663 gated leaks vs 363/669 ungated leaks) and 2024-01-17 audit.
7. Table regeneration from both legacy 4-year Llama 3 predictions and 28-year Qwen2.5-7B / supervised results.
"""

import json
import math
import os
import unittest

import numpy as np
import pandas as pd

from src.baselines import FINRAG, NO_RAG, fade_label, label_from_return
from src.data_cleaning import PROCESSED_V1_CSV, load_v1_compat
from src.evaluate import (
    EVENTS_PER_YEAR,
    HOLDOUT_DEV_BEFORE,
    TRANSACTION_COST,
    benjamini_hochberg,
    bootstrap_ci,
    evaluate_predictions,
    evaluate_rationales,
    holm_bonferroni,
    load_llm_predictions,
    paired_bootstrap,
    strategy_returns,
)
from src.leakage_test import check_leakage_flags, leakage_slot_counts
from src.llm_prompting import get_ollama_model_info
from src.rag_pipeline import TimeGatedGreenBookRAG
from src.runtime import resolve_device, resolve_llm_backend

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEGACY_PREDICTIONS_CSV = os.path.join(ROOT_DIR, "results", "llm_predictions.csv")
QWEN_PREDICTIONS_CSV = os.path.join(ROOT_DIR, "results", "qwen25_predictions.csv")
EVAL_METRICS_JSON = os.path.join(ROOT_DIR, "results", "evaluation_metrics.json")


class TestLabelRuleAndTradingMath(unittest.TestCase):
    def test_label_rule_boundaries(self) -> None:
        self.assertEqual(label_from_return(0.010001), "Up")
        self.assertEqual(label_from_return(0.01), "Flat")
        self.assertEqual(label_from_return(0.0), "Flat")
        self.assertEqual(label_from_return(-0.01), "Flat")
        self.assertEqual(label_from_return(-0.010001), "Down")
        self.assertEqual(label_from_return(0.006, 0.005, -0.005), "Up")
        self.assertEqual(label_from_return(-0.006, 0.005, -0.005), "Down")
        self.assertEqual(label_from_return(0.004, 0.005, -0.005), "Flat")

    def test_sharpe_and_cost_by_hand(self) -> None:
        y_true = ["Up", "Down", "Flat", "Up"]
        y_pred = ["Up", "Down", "Flat", "Down"]
        rets = [0.02, -0.03, 0.005, 0.015]
        net = strategy_returns(y_pred, rets, cost=TRANSACTION_COST)
        expected_net = np.array([
            0.02 - 0.0010,
            0.03 - 0.0010,
            0.0,
            -0.015 - 0.0010,
        ])
        np.testing.assert_allclose(net, expected_net, atol=1e-12)

        expected_sharpe = (expected_net.mean() / expected_net.std(ddof=1)) * math.sqrt(EVENTS_PER_YEAR)
        metrics = evaluate_predictions(y_true, y_pred, rets, n_boot=500, seed=42)
        self.assertAlmostEqual(metrics["sharpe_net"], expected_sharpe, places=10)
        self.assertEqual(metrics["n_trades"], 3)
        self.assertAlmostEqual(metrics["accuracy"], 0.75, places=10)
        self.assertAlmostEqual(metrics["cum_net_return"], float(np.prod(1.0 + expected_net) - 1.0), places=10)

    def test_all_flat_sharpe_is_nan(self) -> None:
        y_true = ["Up", "Down", "Flat", "Flat"]
        y_pred = ["Flat", "Flat", "Flat", "Flat"]
        rets = [0.02, -0.02, 0.002, -0.003]
        metrics = evaluate_predictions(y_true, y_pred, rets, n_boot=200, seed=42)
        self.assertTrue(math.isnan(metrics["sharpe_net"]))
        self.assertEqual(metrics["n_trades"], 0)
        self.assertAlmostEqual(metrics["cum_net_return"], 0.0, places=12)

    def test_bootstrap_and_paired_difference_reproducible(self) -> None:
        y_true = ["Up", "Down", "Flat", "Up", "Flat", "Down", "Up", "Flat"]
        pred_a = ["Up", "Down", "Flat", "Up", "Up", "Down", "Flat", "Flat"]
        pred_b = ["Flat", "Flat", "Flat", "Flat", "Flat", "Flat", "Flat", "Flat"]
        rets = [0.02, -0.02, 0.001, 0.03, 0.002, -0.015, 0.025, -0.001]

        ci1 = bootstrap_ci(y_true, pred_a, rets, n_boot=1000, seed=42)
        ci2 = bootstrap_ci(y_true, pred_a, rets, n_boot=1000, seed=42)
        self.assertEqual(ci1, ci2)

        pb = paired_bootstrap(y_true, pred_a, pred_b, rets, n_boot=1000, seed=42)
        self.assertAlmostEqual(pb["accuracy"]["diff"], 0.75 - 0.375, places=10)
        self.assertLessEqual(pb["accuracy"]["diff_ci95"][0], pb["accuracy"]["diff"])
        self.assertGreaterEqual(pb["accuracy"]["diff_ci95"][1], pb["accuracy"]["diff"])
        self.assertGreaterEqual(pb["accuracy"]["p_value"], 0.0)
        self.assertLessEqual(pb["accuracy"]["p_value"], 1.0)
        self.assertEqual(pb["accuracy"]["n_discordant"], 5)

    def test_multiple_comparison_adjustments(self) -> None:
        raw = [0.01, 0.04, 0.03, float("nan"), 0.20]
        h = holm_bonferroni(raw)
        b = benjamini_hochberg(raw)
        self.assertAlmostEqual(h[0], 0.04, places=10)
        self.assertAlmostEqual(h[2], 0.09, places=10)
        self.assertAlmostEqual(h[1], 0.09, places=10)
        self.assertTrue(math.isnan(h[3]))
        self.assertAlmostEqual(h[4], 0.20, places=10)
        self.assertAlmostEqual(b[0], 0.04, places=10)
        self.assertAlmostEqual(b[2], 0.04 * 4 / 3, places=10)
        self.assertAlmostEqual(b[1], 0.04 * 4 / 3, places=10)
        self.assertTrue(math.isnan(b[3]))
        self.assertAlmostEqual(b[4], 0.20, places=10)


class TestCloudPortabilityAndRationales(unittest.TestCase):
    def test_cloud_mode_never_uses_mps_or_ollama(self) -> None:
        dev = resolve_device(run_env="cloud")
        self.assertIn(dev, ("cuda", "cpu"))
        self.assertNotEqual(dev, "mps")
        backend = resolve_llm_backend(run_env="cloud")
        self.assertFalse(backend["local_only"])
        self.assertEqual(backend["run_env"], "cloud")
        prev = os.environ.get("RUN_ENV")
        os.environ["RUN_ENV"] = "cloud"
        try:
            ollama_info = get_ollama_model_info()
            self.assertEqual(ollama_info["status"], "local_only_disabled_in_cloud")
        finally:
            if prev is None:
                os.environ.pop("RUN_ENV", None)
            else:
                os.environ["RUN_ENV"] = prev

    def test_separates_citation_existence_dates_and_heuristic(self) -> None:
        docs_finrag = pd.DataFrame(
            [
                {
                    "doc_id": "GB_2012_10_24",
                    "meeting_date": "2012-10-24",
                    "public_release_date": "2017-10-24",
                    "outcome_end_date": "2017-11-01",
                    "text": "Real GDP rose 1½ percent in the second quarter.",
                }
            ]
        )
        empty_docs = pd.DataFrame(columns=["doc_id", "meeting_date", "public_release_date", "outcome_end_date", "text"])

        rep_rag = evaluate_rationales(
            ["Citing GB_2012_10_24 (2017-10-24): GDP rose 1.5%."],
            [docs_finrag],
            ["2024-01-17"],
            beige_book_texts=["Economic activity was flat."],
        )
        self.assertEqual(rep_rag["cites_retrieved_doc_rate"], 1.0)
        self.assertEqual(rep_rag["fabricated_doc_id_tag_rate"], 0.0)
        self.assertEqual(rep_rag["unsupported_date_rate"], 0.0)
        self.assertEqual(rep_rag["future_date_rate"], 0.0)
        self.assertEqual(rep_rag["semantic_heuristic"]["ungrounded_pct_rate"], 0.0)

        rep_norag = evaluate_rationales(
            ["Greenbook doc_id: 20190220 (2019-02-20) returned 1.23%."],
            [empty_docs],
            ["2024-01-17"],
            beige_book_texts=["Economic activity was flat."],
        )
        self.assertEqual(rep_norag["cites_retrieved_doc_rate"], 0.0)
        self.assertFalse(rep_norag["has_retrieved_context"])
        self.assertEqual(rep_norag["fabricated_doc_id_tag_rate"], 1.0)
        self.assertEqual(rep_norag["mentions_greenbook_without_context_rate"], 1.0)
        self.assertEqual(rep_norag["unsupported_date_rate"], 1.0)
        self.assertEqual(rep_norag["future_date_rate"], 0.0)
        self.assertEqual(rep_norag["semantic_heuristic"]["ungrounded_pct_rate"], 1.0)


@unittest.skipUnless(
    os.path.exists(PROCESSED_V1_CSV),
    "Requires frozen data/processed/v1/processed_dataset.csv",
)
class TestFrozenV1CorpusAndTableRegeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_v1_compat(PROCESSED_V1_CSV)
        cls.bb = cls.df[cls.df["source"] == "BeigeBook"].reset_index(drop=True)
        cls.rag = TimeGatedGreenBookRAG(cls.df)

    def test_time_gate_strict_inequality_on_all_223_beigebooks(self) -> None:
        self.assertEqual(len(self.bb), 223)
        for _, row in self.bb.iterrows():
            q_date = str(row["public_release_date"])
            res = self.rag.retrieve_context(query_date=q_date, query_text=str(row["text"]), k=3)
            if not res.empty:
                flagged = check_leakage_flags(res, query_date=q_date)
                self.assertEqual(int(flagged["leaks_release_date"].sum()), 0)
                self.assertEqual(int(flagged["leaks_outcome_window"].sum()), 0)
                self.assertEqual(int(flagged["is_leaked"].sum()), 0)

    def test_v1_full_corpus_leakage_diagnostic(self) -> None:
        audit = leakage_slot_counts(self.df, self.rag, k=3)
        self.assertEqual(audit["gated_leaked"], 0)
        self.assertEqual(audit["gated_slots"], 663)
        self.assertEqual(audit["ungated_slots"], 669)
        self.assertEqual(audit["unfilled_embargo_slots"], 6)
        self.assertEqual(audit["gated_slots"] + audit["unfilled_embargo_slots"], audit["ungated_slots"])
        self.assertEqual(len(audit["partial_slot_queries"]), 3)
        self.assertGreater(audit["ungated_leaked"], 300)

    def test_hac_and_block_bootstrap_event_study(self) -> None:
        from src.event_study import _block_bootstrap_corr, _newey_west_ols_test

        rng = np.random.default_rng(42)
        x = np.cumsum(rng.normal(size=120))
        y = -0.6 * x + rng.normal(scale=0.5, size=120)
        hac = _newey_west_ols_test(x, y, max_lag=4)
        self.assertLess(hac["hac_t"], -3.0)
        self.assertLess(hac["hac_p"], 0.01)
        self.assertEqual(hac["hac_lag"], 4)
        blk = _block_bootstrap_corr(x, y, block_len=4, n_boot=500, seed=42)
        self.assertLess(blk["block_ci95"][1], 0.0)
        self.assertLess(blk["block_p_two_sided"], 0.05)

    def test_2024_01_17_audit_example_strictly_prior(self) -> None:
        row = self.bb[self.bb["public_release_date"] == "2024-01-17"].iloc[0]
        res = self.rag.retrieve_context(query_date="2024-01-17", query_text=str(row["text"]), k=3)
        self.assertEqual(len(res), 3)
        self.assertTrue((pd.to_datetime(res["public_release_date"]) < pd.Timestamp("2024-01-17")).all())
        self.assertTrue((pd.to_datetime(res["outcome_end_date"]) < pd.Timestamp("2024-01-17")).all())

    @unittest.skipUnless(os.path.exists(LEGACY_PREDICTIONS_CSV), "Requires legacy results/llm_predictions.csv")
    def test_legacy_4y_baseline_reproducible(self) -> None:
        bb_4y = self.bb[pd.to_datetime(self.bb["public_release_date"]) >= "2022-01-01"].reset_index(drop=True)
        doc_ids = bb_4y["doc_id"].tolist()
        rel_dates = dict(zip(bb_4y["doc_id"], bb_4y["public_release_date"].astype(str)))
        llm = load_llm_predictions(LEGACY_PREDICTIONS_CSV, doc_ids, rel_dates)

        test_bb = bb_4y[pd.to_datetime(bb_4y["public_release_date"]) >= HOLDOUT_DEV_BEFORE].reset_index(drop=True)
        test_ids = test_bb["doc_id"].tolist()
        y_test = test_bb["target_label"].tolist()
        r_test = test_bb["forward_5d_return"].astype(float).tolist()

        fin_p = llm[FINRAG].set_index("doc_id").loc[test_ids, "prediction"].tolist()
        nor_p = llm[NO_RAG].set_index("doc_id").loc[test_ids, "prediction"].tolist()

        m_fin = evaluate_predictions(y_test, fin_p, r_test)
        m_nor = evaluate_predictions(y_test, nor_p, r_test)
        pb = paired_bootstrap(y_test, fin_p, nor_p, r_test)

        self.assertAlmostEqual(m_fin["accuracy"], 0.250, places=3)
        self.assertAlmostEqual(m_nor["accuracy"], 0.3125, places=4)
        self.assertAlmostEqual(pb["accuracy"]["diff"], -0.0625, places=4)
        self.assertAlmostEqual(pb["accuracy"]["p_value"], 0.816, places=2)

    @unittest.skipUnless(
        os.path.exists(QWEN_PREDICTIONS_CSV) and os.path.exists(EVAL_METRICS_JSON),
        "Requires completed Qwen2.5-7B predictions and evaluation_metrics.json",
    )
    def test_qwen25_28y_table_matches_evaluation_metrics_json(self) -> None:
        qwen = pd.read_csv(QWEN_PREDICTIONS_CSV, dtype=str, keep_default_na=False)
        self.assertEqual(len(qwen), 200)
        with open(EVAL_METRICS_JSON, "r", encoding="utf-8") as fh:
            ev = json.load(fh)
        test_bb = self.bb[pd.to_datetime(self.bb["public_release_date"]) >= "2021-01-01"].reset_index(drop=True)
        test_ids = test_bb["doc_id"].tolist()
        y_test = test_bb["target_label"].tolist()
        r_test = test_bb["forward_5d_return"].astype(float).tolist()
        for cond in (
            "No-RAG LLM (Qwen2.5-7B)",
            "GreenBook-RAG (BM25)",
            "GreenBook-RAG (DualTrack-FT)",
            "BeigeBook-RAG (Source Swap)",
            "DualTrack InfoGap-RAG",
        ):
            sub = qwen[qwen["system"] == cond].set_index("doc_id").loc[test_ids]
            m = evaluate_predictions(y_test, sub["prediction"].tolist(), r_test)
            saved = ev["heldout_test_28y"]["systems"][cond]
            self.assertAlmostEqual(m["accuracy"], saved["accuracy"], places=6)
            self.assertAlmostEqual(m["macro_f1"], saved["macro_f1"], places=6)

    def test_v4_shadow_greenbook_zero_embargo_leakage_and_gains(self) -> None:
        v3_json = os.path.join(ROOT_DIR, "results", "shadow_greenbook_evaluation.json")
        if not os.path.exists(v3_json):
            self.skipTest("Requires results/shadow_greenbook_evaluation.json")
        with open(v3_json, "r", encoding="utf-8") as fh:
            v3 = json.load(fh)
        prov = v3["provenance"]
        self.assertEqual(prov["embargo_violations"], 0)
        self.assertGreaterEqual(prov["embargo_fold_checks_passed"], 1500)
        self.assertEqual(prov["matched_philly_greenbooks"], 183)
        self.assertEqual(prov["matched_fomc_policy_actions"], 231)

        sus = v3["regime_classification"]["sustained_slow"]["systems"]
        self.assertGreater(sus["ShadowGB_Blend50"]["auroc"], 0.92)
        self.assertGreater(sus["ShadowGB_PureNLP"]["auroc"], sus["PureMkt"]["auroc"] + 0.15)

        rec = v3["regime_classification"]["recession"]["systems"]
        self.assertGreater(rec["ShadowGB_Full"]["auroc"], 0.88)
        self.assertGreater(rec["ShadowGB_Full"]["auroc"], rec["PureMkt"]["auroc"] + 0.08)

        lab = v3["regime_classification"]["labor_det"]["systems"]
        self.assertGreater(lab["ShadowGB_PureNLP"]["auroc"], lab["PureMkt"]["auroc"] + 0.08)

        mt = v3["multiple_testing_primary_family"]
        self.assertEqual(len(mt), 10)
        for name, stats_d in mt.items():
            self.assertLess(stats_d["p_holm"], 0.05, f"Expected Holm significance on {name}")

        un = v3["continuous_nowcasting"]["oos_2006_2019_pre_covid"]["UNEMP_chg"]["systems"]
        self.assertGreater(un["ShadowGB_PureNLP"]["r2"], 0.40)
        self.assertLess(un["ShadowGB_PureNLP"]["dm_vs_mkt"]["p_two_sided"], 0.02)


if __name__ == "__main__":
    unittest.main()
