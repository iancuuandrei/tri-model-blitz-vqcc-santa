#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
cd "$(dirname "$0")"
source env.sh
mkdir -p evidence
for f in "$@"; do
    bash check.sh "$f" > "evidence/$f.screen.log" 2>&1
    "$py" -B -c "import json; d=json.load(open('$f/vqk.json'));assert d['status']=='PASS' and d['failed_shots']==0 and d['verified_shots']==3133452;print(d['score'])"
done
for f in "$@"; do
    "$py" -B ledger.py "$f" > "evidence/$f.ledger.log" 2>&1
    "$py" -B proof_rewrites.py "$f" > "evidence/$f.affine.log" 2>&1
    "$py" -B branches.py "$f/invsqrt.kmx" > "evidence/$f.sign.log" 2>&1
    "$py" -B domain.py "$f" > "evidence/$f.domain.log" 2>&1
done
for f in "$@"; do
    "$py" -B activation.py "$QHDL_SCRIPTS" "$f" > "evidence/$f.activation.log" 2>"$f/qhdl.log"
done
