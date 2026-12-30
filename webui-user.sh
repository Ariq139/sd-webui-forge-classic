#!/usr/bin/env bash

# export PYTHON=
# export GIT=
# export VENV_DIR=

# export TORCH_COMMAND="pip install torch==2.12.0 torchvision==0.27.0"

export COMMANDLINE_ARGS="--uv --experimental --aimdo --pynvml --cuda-allocator native"

# AIMDO is optional: install comfy-aimdo in the Forge Python environment.
# Additional opt-in tests: --experimental-resident-stage-graphs --experimental-staged-weight-graphs --experimental-complex-adapter-bypass --enable-triton-backend

# --skip-python-version-check --skip-torch-cuda-test --skip-version-check --skip-prepare-environment --skip-install

exec "$(dirname "$0")/webui.sh"
