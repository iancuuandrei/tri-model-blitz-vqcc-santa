#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
name="${1:-rebuilt}"
read -r table bits batch < <(python3 -B -c 'import json; d=json.load(open("selection.json")); print(d["npz"],d["bits"],d["J"])')
bash ws.sh compile "$table" "$bits" "$batch" "$name"
bash ws.sh independent.py "$name"
bash ws.sh admit "$name"
bash ws.sh check_release.py "$name" "$table"

