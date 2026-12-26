#!/usr/bin/env bash
# Runs every experiment of the paper and renders the figures.
# Usage: scripts/reproduce_paper.sh [workers]   (run from the repository root)
set -euo pipefail
WORKERS="${1:-4}"

xlis download
xlis estimates --rho 0.1 0.2 0.3 0.5 0.7
xlis predict --out results
xlis run configs/paper/main.yaml configs/paper/ablation.yaml configs/paper/sensitivity.yaml \
         configs/paper/robustness.yaml configs/paper/overhead.yaml --out results --workers "$WORKERS"

if [[ "${RETRAIN_AGENT:-0}" == "1" ]]; then
  xlis download --training-trace
  xlis train-agent --checkpoint checkpoints/adaptivegate_xl.pt --log results/agent_training.json
fi

xlis figures --results results --out figures --data-figure
xlis report results/main.jsonl --where trace=conv --cols rate
xlis report results/main.jsonl --where trace=code --cols rate
