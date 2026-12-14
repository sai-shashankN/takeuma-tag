#!/usr/bin/env bash
# Takeuma Tag — Linux setup for the RL lift pipeline (Windows env pinned below).
# Run from the project root (the folder containing rig/):  bash rig/walking/rl-lift/linux-setup.sh
set -euo pipefail
PY=${PY:-python3.13}
# no system 3.13 on Ubuntu 24.04: install it without sudo via uv (~/.local/bin/uv)
command -v "$PY" >/dev/null || { command -v uv >/dev/null && uv python install 3.13 && PY=$(uv python find 3.13); }
command -v "$PY" >/dev/null || [ -x "$PY" ] || { echo "Need Python 3.13 (Windows used 3.13.3). Set PY=/path/to/python3.13"; exit 1; }
"$PY" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# RTX 5070 (Blackwell): the PyPI Linux build of 2.14.1 ships CUDA 13.0 (the cu128 index stops at 2.11). Training here is CPU (SB3), the GPU matters for the Warp port.
pip install "torch==2.14.1"
pip install "numpy==2.5.5" "mujoco==3.17.0" "gymnasium==1.4.0" "stable-baselines3==2.9.2" "tensorboard==2.22.0" "pillow==13.0.0"
python - <<'PY'
import torch, mujoco, gymnasium, stable_baselines3, numpy
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("mujoco", mujoco.__version__, "gymnasium", gymnasium.__version__, "sb3", stable_baselines3.__version__, "numpy", numpy.__version__)
PY
cat > .venv/takeuma-env.sh <<'ENV'
# source .venv/takeuma-env.sh   (from the project root)
export PYTHONPATH="rig:rig/walking/noclip-v3/sway-v3.2:rig/walking/rl-lift"
export PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export SWAY_BASE_GAIN=1 LIFT_LQR_ALPHA=1 LIFT_RES_SCALE=1 LIFT_RES_ZERO_HOLD=0
export LIFT_WORKERS=${LIFT_WORKERS:-28}
ENV
echo "Done. Next: source .venv/bin/activate && source .venv/takeuma-env.sh, then follow rig/walking/rl-lift/linux-setup.md"
