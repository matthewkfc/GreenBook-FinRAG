"""Unit tests for versioned data cleaning (v1.0.0) and loud schema/leakage validation."""

import os
import unittest

import pandas as pd

from src.data_cleaning import (
    PROCESSED_V1_CSV,
    assign_coverage_era,
    assign_split,
    assign_ternary_label,
    deduplicate_documents,
    is_bb_boilerplate,
    normalize_fed_text_v1,
    sha256_text,
    truncate_sentence_boundary,
)
from src.runtime import resolve_device
from src.validate_data import DataValidationError, validate_v1_dataframe


class TestDataCleaningV1(unittest.TestCase):
    def test_nfkc_hyphen_and_header_normalization(self) -> None:
        raw = "Class II FOMC - Restricted (FR) I-2 Manufac-\nturing ﬁnancial\u00a0output rose 1½ percent."
        cleaned = normalize_fed_text_v1(raw)
        self.assertNotIn("Class II FOMC", cleaned)
        self.assertNotIn("I-2", cleaned)
        self.assertIn("Manufacturing", cleaned)
        self.assertIn("financial", cleaned)  # NFKC expands ﬁ ligature
        self.assertIn("11⁄2", cleaned.replace(" ", "")) if "⁄" in cleaned else self.assertIn("1", cleaned)

    def test_boilerplate_filter(self) -> None:
        self.assertTrue(is_bb_boilerplate("Skip to content Districts Boston New York Philadelphia"))
        self.assertTrue(is_bb_boilerplate("Official websites use .gov A .gov website belongs to an official"))
        self.assertFalse(is_bb_boilerplate("Economic activity expanded at a moderate pace across most Federal Reserve Districts."))

    def test_sentence_boundary_truncation(self) -> None:
        txt = "First sentence here. " + ("Economic activity expanded moderately across districts. " * 100)
        trunc = truncate_sentence_boundary(txt, max_chars=500)
        self.assertLessEqual(len(trunc), 500)
        self.assertTrue(trunc.endswith("."))

    def test_ternary_label_boundaries(self) -> None:
        self.assertEqual(assign_ternary_label(0.010001), "Up")
        self.assertEqual(assign_ternary_label(0.01), "Flat")
        self.assertEqual(assign_ternary_label(0.0), "Flat")
        self.assertEqual(assign_ternary_label(-0.01), "Flat")
        self.assertEqual(assign_ternary_label(-0.010001), "Down")

    def test_deduplication(self) -> None:
        h = sha256_text("sample text")
        df = pd.DataFrame(
            [
                {"source": "greenbook", "meeting_date": "2000-02-02", "text_sha256": h},
                {"source": "greenbook", "meeting_date": "2000-02-02", "text_sha256": h},
                {"source": "beige_book", "meeting_date": "2000-02-02", "text_sha256": h},
            ]
        )
        deduped, dropped = deduplicate_documents(df)
        self.assertEqual(dropped, 1)
        self.assertEqual(len(deduped), 2)

    def test_coverage_era_and_split_assignment(self) -> None:
        self.assertEqual(assign_coverage_era("1995-03-28"), "era1_gb_early_1993_1997")
        self.assertEqual(assign_coverage_era("2001-05-15"), "era2_gb_html_bb_1998_2005")
        self.assertEqual(assign_coverage_era("2008-09-16"), "era3_gfc_transition_2006_2010")
        self.assertEqual(assign_coverage_era("2015-12-16"), "era4_tealbook_modern_2011_2020")
        self.assertEqual(assign_coverage_era("2024-01-17"), "era5_heldout_postcovid_2021_2025")
        self.assertEqual(assign_split("greenbook", "2005-02-02"), "corpus_pool")
        self.assertEqual(assign_split("beige_book", "2010-01-13"), "train")
        self.assertEqual(assign_split("beige_book", "2019-07-17"), "dev")
        self.assertEqual(assign_split("beige_book", "2024-01-17"), "test")

    def test_cloud_device_resolver_never_returns_mps(self) -> None:
        dev = resolve_device(run_env="cloud")
        self.assertIn(dev, ("cuda", "cpu"))
        self.assertNotEqual(dev, "mps")

    def test_validator_rejects_embargo_violation_and_overlap(self) -> None:
        txt = "Economic activity expanded modestly across Federal Reserve Districts with steady payroll gains and moderate consumer demand throughout the reporting period across manufacturing and services."
        h = sha256_text(txt)
        bad_df = pd.DataFrame(
            [
                {
                    "doc_id": "GB_2020_01_29",
                    "source": "tealbook_a",
                    "meeting_date": "2020-01-29",
                    "public_release_date": "2022-01-29",  # VIOLATION: < +5 years!
                    "outcome_start": "2022-01-31",
                    "outcome_end": "2022-02-07",
                    "text": txt,
                    "label": "Up",
                    "forward_return": 0.02,
                    "hist_return_close_to_close": 0.01,
                    "hist_return_open_to_open": 0.01,
                    "release_timestamp_granularity": "calendar_date_only",
                    "split": "corpus_pool",
                    "text_sha256": h,
                    "pdf_sha256": h,
                    "html_sha256": "",
                    "extraction_method": "pdfplumber_margin_crop",
                    "cleaning_version": "v1.0.0",
                    "source_url": "https://www.federalreserve.gov/monetarypolicy/files/FOMC20200129tealbooka20200117.pdf",
                    "fetch_timestamp": "2026-12-19T00:00:00+00:00",
                    "coverage_era": "era4_tealbook_modern_2011_2020",
                }
            ]
        )
        with self.assertRaises(DataValidationError):
            validate_v1_dataframe(bad_df)

    @unittest.skipUnless(os.path.exists(PROCESSED_V1_CSV), "Requires data/processed/v1/processed_dataset.csv")
    def test_v1_processed_dataset_passes_loud_validator(self) -> None:
        df = pd.read_csv(PROCESSED_V1_CSV, keep_default_na=False)
        info = validate_v1_dataframe(df)
        self.assertTrue(info["valid"])
        self.assertGreater(info["gap_train_dev_days"], 25)
        self.assertGreater(info["gap_dev_test_days"], 25)


if __name__ == "__main__":
    unittest.main()
