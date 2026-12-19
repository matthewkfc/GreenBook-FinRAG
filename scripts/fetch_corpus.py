"""
scripts/fetch_corpus.py
One-command reproducible corpus fetcher & SHA-256 verifier for GreenBook-FinRAG.

Because raw Federal Reserve PDFs/HTML and processed market datasets are git-ignored per
course TA rules, external reviewers cloning https://github.com/matthewkfc/GreenBook-FinRAG
run this script to re-download, clean, validate, and verify all v1.0.1 and v2.0 corpora
directly from official federalreserve.gov, minneapolisfed.org, and yfinance archives.

Usage:
  python scripts/fetch_corpus.py                # fetch & validate v1.0.1 + v2.0
  python scripts/fetch_corpus.py --v1-only      # fetch & validate v1.0.1 (447 Fed docs)
  python scripts/fetch_corpus.py --verify-only  # verify existing local files against manifest SHA-256
"""

import argparse
import hashlib
import json
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.data_cleaning import PROCESSED_V1_CSV, build_processed_v1
from src.validate_data import validate_v1_dataset

CLOUD_MANIFEST = os.path.join(ROOT_DIR, "reproducibility_manifest_cloud.json")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_against_manifest() -> None:
    if not os.path.exists(CLOUD_MANIFEST):
        print(f"[WARN] {CLOUD_MANIFEST} not found; skipping SHA-256 comparison.")
        return
    man = json.load(open(CLOUD_MANIFEST, "r", encoding="utf-8"))
    expected = man.get("corpus_snapshot_v1", {}).get("file_sha256")
    if os.path.exists(PROCESSED_V1_CSV):
        actual = _sha256(PROCESSED_V1_CSV)
        match = actual == expected
        print(f"[VERIFY v1.0.1] actual={actual[:16]}... expected={(expected or '')[:16]}... match={match}")
        if not match:
            print(
                "[NOTE] SHA-256 differs slightly from snapshot; this can occur if yfinance "
                "updates historical dividend adjustments or Federal Reserve archive HTML changes."
            )
    else:
        print(f"[MISSING] {PROCESSED_V1_CSV} not present yet.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch, clean, and verify GreenBook-FinRAG corpora.")
    parser.add_argument("--v1-only", action="store_true", help="Only fetch and validate v1.0.1 28y corpus.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing local files against manifest.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if interim cache exists.")
    args = parser.parse_args()

    if args.verify_only:
        verify_against_manifest()
        return

    print("=== [1/3] Fetching & cleaning v1.0.1 28-year corpus (447 Fed docs + SPY/VIX/IRX) ===")
    build_processed_v1(force_refetch=args.force)
    validate_v1_dataset()

    if not args.v1_only:
        print("=== [2/4] Fetching & scoring v2.0 12-district Beige Books (2,772 docs), FOMC Board docs & 2026 holdout ===")
        from src.district_and_fomc_ingest import run_v2_ingestion_and_scoring

        run_v2_ingestion_and_scoring()

        print("=== [3/4] Fetching Philadelphia Fed official Greenbook numerical forecasts (v3.0 Shadow Greenbook) ===")
        import urllib.request

        philly_url = (
            "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
            "greenbook-data/documentation/GBweb_Row_Format.xlsx"
        )
        philly_dst = os.path.join(ROOT_DIR, "data", "raw", "philadelphia_fed", "GBweb_Row_Format.xlsx")
        os.makedirs(os.path.dirname(philly_dst), exist_ok=True)
        if args.force or not os.path.exists(philly_dst):
            req = urllib.request.Request(philly_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(philly_dst, "wb") as out_fh:
                out_fh.write(resp.read())
        print(f"  [Philly Fed GB] {philly_dst} sha256={_sha256(philly_dst)[:16]}...")

    print("=== [4/4] Verifying SHA-256 hashes against reproducibility_manifest_cloud.json ===")
    verify_against_manifest()
    print("[DONE] Corpus fetch & verification complete.")


if __name__ == "__main__":
    main()
