#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/train_unified_fusion_distill.py --smoke --device cuda
python scripts/train_unified_fusion_distill.py --train --device cuda --no-extra-rest --photo-manifest results/photic_coverage/packed_candidates.csv --photo-guard 3500 --experiment-name unified_fusion_73_guard3500
python scripts/train_unified_fusion_distill.py --train --device cuda --extra-rest --photo-manifest results/photic_coverage/packed_candidates.csv --photo-guard 3500 --experiment-name unified_fusion_extra87_guard3500
python scripts/train_unified_fusion_distill.py --train --device cuda --extra-rest --photo-manifest results/photic_coverage/guard1000_packed_candidates.csv --photo-guard 1000 --experiment-name unified_fusion_extra87_guard1000
