#!/usr/bin/env bash
# Create a W&B sweep for one Transformer notebook and start an agent for it in the background.
#   bash sweep/run_sweep.sh pretrained   # or: random
set -euo pipefail
cd "$(dirname "$0")/.."  # project root

[ -f .env ] || { echo "missing $(pwd)/.env, create it: echo \"WANDB_API_KEY=<your key>\" > .env"; exit 1; }
set -a; source .env; set +a  # credentials for the wandb CLI, the notebooks read .env themselves
python3 -m pip install -q -r requirements.txt

cd "models/project_2/$1"
sweep=$(wandb sweep sweep.yaml 2>&1 | tee /dev/stderr | sed 's/\x1b\[[0-9;]*m//g' | grep -o "wandb agent [^ ]*" | cut -d' ' -f3)
nohup wandb agent "$sweep" > agent.log 2>&1 &
echo "agent started for sweep $sweep, log: models/project_2/$1/agent.log"
