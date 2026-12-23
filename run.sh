#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
if [[ -n "${PYTHON:-}" ]]; then
  task_python="$PYTHON"
elif [[ -x .venv/bin/python ]]; then
  task_python=.venv/bin/python
else
  task_python=python3
fi
exec "$task_python" -m retrieval.cli "$@"
