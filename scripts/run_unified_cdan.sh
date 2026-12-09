#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/train_unified_cdan.py --mode cdan --extra-rest --smoke
python scripts/train_unified_cdan.py --mode cdan --train
python scripts/train_unified_cdan.py --mode cdan --extra-rest --train
