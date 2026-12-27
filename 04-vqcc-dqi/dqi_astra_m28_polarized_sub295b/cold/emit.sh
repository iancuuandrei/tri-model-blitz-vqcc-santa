#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
python -uB jet_macros.py
python -uB stack/run.py
