#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source venv/bin/activate

echo "=== Controlled 5-Fold Comparison: Spectral vs Connectivity+Bandpower Fold-Isolated Resting Reference (~20-25 min on B200) ==="
python scripts/compare_resting_reference_distillation.py --train --device cuda
