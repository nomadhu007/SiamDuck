#!/bin/sh
# SiamDuck on-board runtime: virtualenv + numpy + onnxruntime (+ speech).
# Does not use apt (the Debian 11 repositories on the Radxa image are incomplete).
# PIP_INDEX may point at a mirror, e.g. PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/
set -e
M=${PIP_INDEX:-https://pypi.org/simple/}
if [ ! -x ~/siamduck/venv/bin/python ]; then
  python3 -m pip install --user -q -i $M virtualenv
  python3 -m virtualenv -q ~/siamduck/venv
fi
~/siamduck/venv/bin/pip install -q -i $M "numpy<2" onnxruntime edge-tts imageio-ffmpeg
~/siamduck/venv/bin/python -c "import numpy, onnxruntime; print('ENV_OK', numpy.__version__, onnxruntime.__version__)"
