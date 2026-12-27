#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
# Refresh the mounted working directory after the forked component tests.
here="$PWD"
cd /
cd "$here"
"$PY" -uB "$here/jet_macros.py"
cd /
cd "$here"
"$PY" -uB "$here/stack/code/component.py" --src "$PWD/stack/conf_build" --official "$OFFICIAL" --out "$PWD/stack" fullnp
