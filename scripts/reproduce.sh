#!/usr/bin/env bash
set -euo pipefail

python -m pytest
MPLCONFIGDIR="${MPLCONFIGDIR:-.mplconfig}" \
  python -m decision_memory.cli run-all --config configs/full.yaml
