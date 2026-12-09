#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/train_connectivity_cdan.py --mode cdan --extra-rest --smoke
python scripts/train_connectivity_cdan.py --mode source_only --train
python scripts/train_connectivity_cdan.py --mode cdan --train
python scripts/train_connectivity_cdan.py --mode source_only --extra-rest --train
python scripts/train_connectivity_cdan.py --mode cdan --extra-rest --train
