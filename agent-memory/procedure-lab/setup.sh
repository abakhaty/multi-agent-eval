#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.venv/bin/python -m pip install --only-binary=:all: 'transformers==4.57.6' 'safetensors==0.8.0' 'tokenizers==0.22.2' 'numpy==2.3.5'
.venv/bin/python fetch.py
.venv/bin/python -m unittest test_procedure verify
