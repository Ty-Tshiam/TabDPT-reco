"""
TabDPT Product Recommendation Pipeline CLI Runner.

Provides a unified command-line interface to execute data preparation and feature
engineering stages individually or end-to-end:

Usage:
    # Run the production pipeline (Stage 1 -> Stage 2 -> Stage 3 context tensor)
    python src/run_pipeline.py --stage all

    # Run individual stages
    python src/run_pipeline.py --stage 1         # Polars cleaning & 81-feature engineering
    python src/run_pipeline.py --stage 2         # Categorical encoding & global normalization
    python src/run_pipeline.py --stage 3         # 73,968-row uniform context (context.pt / y.pt)
    python src/run_pipeline.py --stage ablation  # Stratified 91k ablation (NOT production)
    python src/run_pipeline.py --stage sync-redis
"""

import argparse
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ensure_directories_exist
from src.stages.stage1_polars_features import run_stage1
from src.stages.stage2_encode_normalize import run_stage2
from src.stages.stage3_context_builder import run_stage3
from src.stages.stage3_stratified_ablation import run_stratified_ablation


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="TabDPT Santander Product Recommendation Pipeline Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Stages:
  1: Polars Data Cleaning & Feature Engineering (Raw CSV -> Parquet)
  2: Categorical Frequency Encoding & Global Normalization (Features -> Normalized Parquet)
  3: Production context tensor: 16 x 4,623 = 73,968 uniform rows (context.pt, y.pt, MANIFEST.json)
  ablation: Stratified 6-strata ablation tensor (context_stratified.pt, y_stratified.pt)
  sync-redis: Ingest materialized customer features into the Redis Feature Store
  all: Run Stages 1, 2, and 3 sequentially (production path)
        """,
    )
    parser.add_argument(
        "--stage",
        choices=["1", "2", "3", "context", "ablation", "sync-redis", "all"],
        default="all",
        help="Pipeline stage to execute (default: all). 'context' is an alias for '3'.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild context tensors even if valid artifacts already exist.",
    )
    return parser.parse_args()


def main():
    """Main execution entrypoint."""
    args = parse_args()
    ensure_directories_exist()

    print("=" * 70)
    print(f"TabDPT Pipeline Runner - Target Stage: {args.stage.upper()}")
    print("=" * 70)
    start_time = time.time()

    if args.stage in ("1", "all"):
        print("\n>>> Launching Stage 1: Polars Data Cleaning & Feature Engineering...")
        t0 = time.time()
        run_stage1()
        print(f">>> Stage 1 Finished in {time.time() - t0:.1f}s")

    if args.stage in ("2", "all"):
        print(
            "\n>>> Launching Stage 2: Categorical Frequency Encoding & Global Normalization..."
        )
        t0 = time.time()
        run_stage2()
        print(f">>> Stage 2 Finished in {time.time() - t0:.1f}s")

    if args.stage in ("3", "context", "all"):
        t0 = time.time()
        run_stage3(force=args.force)
        print(f">>> Stage 3 Finished in {time.time() - t0:.1f}s")

    if args.stage == "ablation":
        print(
            "\n>>> Launching Stage 3 Ablation: Stratified Sampling & Tensor Export..."
        )
        print(
            "    NOTE: writes context_stratified.pt / y_stratified.pt; "
            "the production context is untouched."
        )
        t0 = time.time()
        run_stratified_ablation()
        print(f">>> Stage 3 ablation finished in {time.time() - t0:.1f}s")

    if args.stage in ("sync-redis",):
        print("\n>>> Launching Feature Store Sync to Redis...")
        t0 = time.time()
        from scripts.sync_features_to_redis import sync_archetypes
        from src.features.feature_store import RedisFeatureStore

        fs = RedisFeatureStore()
        sync_archetypes(fs)
        print(f">>> Redis Sync Finished in {time.time() - t0:.1f}s")

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"Pipeline finished successfully in {elapsed:.1f}s!")
    print("=" * 70)


if __name__ == "__main__":
    main()
