#!/usr/bin/env bash
set -euo pipefail
python -I -uB "$PWD/stack/code/component.py" --src "$PWD/stack/conf_build" --official "$VQCC_OFFICIAL" --out "$PWD/stack" fullnp
