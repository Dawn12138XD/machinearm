#!/bin/zsh
set -eu
cd -- "${0:A:h}"
exec "${MUJOCO_PYTHON:-../../mujoco/bin/python}" -B experiment.py "$@"
