@echo off

:: set PYTHON=
:: set GIT=
:: set VENV_DIR=

set COMMANDLINE_ARGS=--experimental --aimdo --pynvml --cuda-allocator native

:: AIMDO is optional: install comfy-aimdo in the Forge Python environment.
:: Additional opt-in tests: --experimental-resident-stage-graphs --experimental-staged-weight-graphs --experimental-complex-adapter-bypass --enable-triton-backend

:: --xformers --sage --uv
:: --pin-shared-memory --cuda-malloc --cuda-stream
:: --skip-python-version-check --skip-torch-cuda-test --skip-version-check --skip-prepare-environment --skip-install

call webui.bat
