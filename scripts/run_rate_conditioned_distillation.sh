#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source venv/bin/activate

echo "=== Exploratory 5-Fold Test: Per-Window Flash-Rate FiLM Conditioning (+/- Dynamic Harmonic Notch, ~10-12 min on B200) ==="
python scripts/train_rate_conditioned_distillation.py --train --device cuda
