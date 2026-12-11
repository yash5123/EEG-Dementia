#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source venv/bin/activate

echo "=== Full 73-Fold LOSO Comparison Suite (~1-1.5h on B200 with 4 CUDA workers, 5 seeds + SWA) ==="
python scripts/run_loso_comparison.py --train --device cuda --workers 4 --seeds 5
