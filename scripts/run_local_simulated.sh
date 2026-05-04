#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../backend"
export $(grep -v '^#' ../configs/local.simulated.env | xargs)
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
neurodiffusion-server
