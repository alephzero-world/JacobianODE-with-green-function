#!/usr/bin/env bash
set -euo pipefail

ROOT=/workspace/fhn-green-jacobianode-clean-20261201/four_model_fixed20_p50_20261202
PYTHON=/workspace/lanmm-903eee2/code/.venv-gpu-pilot/bin/python
export PYTHONPATH=/workspace/fhn-green-jacobianode-clean-20261201/code
cd "$ROOT"

COMMON=(--seeds 42 43 44 45 46 --noise-percent 0 --steps 78000
        --max-minutes 20 --checkpoint-every 5 --plateau-patience 50 --fixed-time-budget)

"$PYTHON" RUN_FHN_GPU_MAIN.py train --arm jacobianode "${COMMON[@]}" \
  --jacobian-scaling none --output "$ROOT/runs/JODE"
"$PYTHON" RUN_FHN_GPU_MAIN.py train --arm scaled_jacobianode "${COMMON[@]}" \
  --jacobian-scaling output_only --output "$ROOT/runs/sJODE"
"$PYTHON" RUN_FHN_GPU_MAIN.py train --arm green_jacobianode "${COMMON[@]}" \
  --jacobian-scaling none --output "$ROOT/runs/gJODE"
"$PYTHON" RUN_FHN_GPU_MAIN.py train --arm scaled_jacobianode_green_rollout "${COMMON[@]}" \
  --jacobian-scaling output_only --output "$ROOT/runs/gsJODE"
