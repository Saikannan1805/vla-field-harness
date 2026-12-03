#!/usr/bin/env bash
# Reproduce the run behind the README results table.
#
# Around 90 seconds on a laptop. No GPU, no checkpoint, no simulator.
set -euo pipefail

vla-harness run \
  --policies color_tracker oracle \
  --suite full \
  --episodes 25 \
  --output results

vla-harness report \
  --results results/trajectories.jsonl \
  --output results/report.html

echo "Open results/report.html"
