#!/usr/bin/env bash
# The explorations next to the study: run.sh [--dry-run]. CPU only, about a minute; output goes to review_*.txt here.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:../../../../src:../../../../scripts
run() { for x in "$@"; do if [ -n "$DRY" ]; then ../../../../envs/jax/.venv/bin/python review_$x.py --dry-run; else { echo "commit $(git rev-parse HEAD)$(git diff --quiet HEAD -- ../../../../src ../../../../scripts . || echo -dirty)"; ../../../../envs/jax/.venv/bin/python review_$x.py; } > review_$x.txt; fi; done; }
DRY=$1
run d8 noise & run stuck turn & wait
