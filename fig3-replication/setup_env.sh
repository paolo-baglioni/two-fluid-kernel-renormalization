#!/bin/bash
# Creates a virtual environment from a lock file (every package pinned, with hashes).
#   bash setup_env.sh hmc      -> .venv-hmc     (Python 3.14, NVIDIA GPU, CUDA 12 wheels)
#   bash setup_env.sh hmc-cpu  -> .venv-hmc     (Python 3.14, CPU only)
#   bash setup_env.sh theory   -> .venv-theory  (Python 3.9)
# Set PYTHON=/path/to/python if the right version is not on the PATH, e.g. one made with
#   conda create -p ./.py314 python=3.14 && PYTHON=./.py314/bin/python bash setup_env.sh hmc
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  hmc)     lock=requirements/hmc-cuda12.lock; venv=.venv-hmc;    want=3.14 ;;
  hmc-cpu) lock=requirements/hmc-cpu.lock;    venv=.venv-hmc;    want=3.14 ;;
  theory)  lock=requirements/theory.lock;     venv=.venv-theory; want=3.9 ;;
  *) echo "usage: bash setup_env.sh hmc | hmc-cpu | theory" >&2; exit 1 ;;
esac
py=${PYTHON:-python$want}
have=$("$py" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
[ "$have" = "$want" ] || { echo "need Python $want, $py is $have" >&2; exit 1; }
"$py" -m venv "$venv"
"$venv/bin/python" -m pip install --require-hashes -r "$lock"
echo "ready: $venv"
