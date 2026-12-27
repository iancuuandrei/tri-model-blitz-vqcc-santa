#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
"$PY" -uB jet_macros.py
"$PY" -uB stack/code/component.py --src "$PWD/stack/conf_build" --official "$OFFICIAL" --out "$PWD/stack" fullnp
