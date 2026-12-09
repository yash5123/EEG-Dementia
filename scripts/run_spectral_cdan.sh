#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/train_spectral_cdan.py --mode cdan --smoke
python scripts/train_spectral_cdan.py --mode source_only --train
python scripts/train_spectral_cdan.py --mode dann --train
python scripts/train_spectral_cdan.py --mode cdan --train
