#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source venv/bin/activate

echo "=== 1/2: EMG-regularized resting-to-photic distillation (~4-5 min on B200) ==="
python scripts/run_emg_robust_distillation.py --smoke --device cuda
python scripts/run_emg_robust_distillation.py --train --device cuda

echo "=== 2/2: 10-split independent stratified 5-fold retraining robustness (~39 min on B200) ==="
python scripts/run_multisplit_distillation.py --smoke --device cuda
python scripts/run_multisplit_distillation.py --train --device cuda --splits 10
