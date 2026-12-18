#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# All checks and experiments run offline after setup.sh.
export HF_HUB_OFFLINE=1
.venv/bin/python run.py
.venv/bin/python learning.py
.venv/bin/python cues.py
.venv/bin/python rehearsal.py
.venv/bin/python analyze.py
.venv/bin/python render.py --html replication/Procedure_Study.html
