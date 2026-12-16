"""CLI wrapper for the production context builder (Stage 3).

The implementation lives in :mod:`src.stages.stage3_context_builder`; this script
exists so the documented command keeps working:

    python scripts/build_context_tensor.py
    python scripts/build_context_tensor.py --samples-per-class 4623 --seed 42
    python scripts/build_context_tensor.py --force          # rebuild in place
    python scripts/build_context_tensor.py --manifest-only  # record existing artifact

Stage 3 (``python src/run_pipeline.py --stage 3``) invokes the same code path.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.stages.stage3_context_builder import main

if __name__ == "__main__":
    raise SystemExit(main())
