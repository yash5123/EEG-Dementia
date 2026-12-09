#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/train_dann.py --smoke
python scripts/train_dann.py --train
