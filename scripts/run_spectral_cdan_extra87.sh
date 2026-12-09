#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/train_spectral_cdan.py --mode cdan --extra-rest --im-weight 0.08 --coral-weight 50 --max-epochs 35 --smoke
python scripts/train_spectral_cdan.py --mode source_only --extra-rest --max-epochs 35 --train
python scripts/train_spectral_cdan.py --mode cdan --extra-rest --im-weight 0.08 --coral-weight 50 --max-epochs 35 --train
