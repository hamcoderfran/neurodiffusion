#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../backend"
export $(grep -v '^#' ../configs/local.tribe.env | xargs)
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install torch==2.3.0 torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -e '.[tribe,clip]'
huggingface-cli whoami || huggingface-cli login
neurodiffusion-server
