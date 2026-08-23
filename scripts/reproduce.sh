#!/usr/bin/env bash
set -euo pipefail

python -m lifelong_memory.run --config configs/main.yaml
# TODO: add deterministic aggregation and figure-generation commands.

