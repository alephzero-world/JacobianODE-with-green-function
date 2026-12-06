#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
cuda_major="${1:-13}"
if [[ "$cuda_major" != 12 && "$cuda_major" != 13 ]]; then
  echo "Usage: $0 [12|13]" >&2
  exit 2
fi
nvidia-smi
python3 -m venv code/.venv-gpu-pilot
python=code/.venv-gpu-pilot/bin/python
"$python" -m pip install "jax[cuda${cuda_major}]==0.8.1" \
  -r code/experiments/exp_spin_fhn/requirements.txt
"$python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0

spin_dir=code/.spin-ode-v1.0.0
if [[ ! -d "$spin_dir/.git" ]]; then
  git clone --depth 1 --branch v1.0.0 https://github.com/pvvq/SPIN-ODE.git "$spin_dir"
fi
[[ "$(git -C "$spin_dir" rev-parse HEAD)" == 3010e2b991df5ab92091855a2164af0f49b577fb ]]
git -C "$spin_dir" diff --exit-code HEAD -- nn_jax.py
