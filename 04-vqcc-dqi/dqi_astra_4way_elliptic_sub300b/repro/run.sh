#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Extract source.zip in a fresh directory, point to the official data and Python.
set -eo pipefail
cd "$(dirname "$0")"
: "${DQI_VENV:?Set DQI_VENV to an absolute path to the Python 3.13 environment}"
: "${DQI_DATA:?Set DQI_DATA to the parent directory of the official folder}"
test -f "$DQI_DATA/official/kickmix/kickmix.so"
test -f "$DQI_DATA/official/verifiers/dqi/verify_submission_dqi.py"
test -x "$DQI_VENV/bin/python"
case $DQI_VENV:$DQI_DATA in /*:/*) ;; *) echo "Use absolute Linux paths" >&2; exit 1 ;; esac
project=04-google-quantum-vqcc
home=$project/sota_strike/dqi_astra_313b_to_sub295b
test ! -e "$home/fusion" || { echo 'Extract a fresh source directory' >&2; exit 1; }
if [ ! -e "$project/data" ]; then ln -s "$DQI_DATA" "$project/data"; fi
test "$project/data" -ef "$DQI_DATA"
cd "$home"
bash compile.sh
if [[ "$1" == "--compile-only" ]]; then exit 0; fi
bash scope.sh python -Bu test_wave.py
bash scope.sh python -Bu halves.py
bash scope.sh python -Bu validate.py both dqi.kmb receipts/candidate --count 5 --threads 3
bash scope.sh python -Bu regress.py
bash scope.sh python -Bu meter.py dqi.kmb receipts/stages.json 8 1

