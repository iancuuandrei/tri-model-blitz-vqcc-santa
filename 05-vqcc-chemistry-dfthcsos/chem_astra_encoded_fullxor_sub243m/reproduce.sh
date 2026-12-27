#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Extract source.zip in a new directory within sota_strike. This script
# does not read the submitted archive or any third-party circuits.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -lt 1 || $1 != --local ]]; then exec bash run.sh bash reproduce.sh --local "$@"; fi
shift
P="${VQ_PYTHON:-$HOME/opus55_venv/bin/python}"
export VQ_PYTHON="$P"
unset C4_OPTIMIZE DEBUG_TOWER TOWER
build() {
  for m in cuts exacttail meet windows; do
    g++ -std=c++20 -O3 -march=native -fPIC -shared "$m.cc" -o "$m.so"
  done
  g++ -std=c++20 -O3 -march=native -fPIC -shared -Ivendor/jakedamico-vqcc parity.cc -o parity.so
}
solve() {
  build
  mkdir -p run27
  for k in 0 5 7 11; do
    TOWER=6 "$P" -u steer.py "$k" run27 1 27 20
  done
  "$P" -u exacttail.py exact 0 1 5 7 11
  "$P" -u holes.py 3 paired3 75 475
  "$P" -u rejoin.py paired3 4 paired4 715
  "$P" -u lastblock.py 10 row10 20
  "$P" -u holes.py 13 paired13 75 475
  "$P" -u rejoin.py paired13 14 joint14 713 yes
  "$P" -u holes.py 14 joined14 16 475 joint14
  "$P" -u select_family.py rebuilt exact
  "$P" - <<'PY'
import numpy as np
from pathlib import Path
for k in range(15):
    name=f'angle_k_{k}.plan'
    assert (Path('plans')/name).read_bytes()==(Path('rebuilt')/name).read_bytes(),name
for key,v in np.load('plans/factor.npz').items():
    assert np.array_equal(v,np.load('rebuilt/factor.npz')[key]),key
print('MATCH: 15 plans and all numerical entries')
PY
}
case "${1:-emit}" in
  solve) solve ;;
  fixed)
    mkdir -p frozen_plans
    for k in 0 1 5 7 10 11; do cp "plans/angle_k_$k.plan" frozen_plans/; done
    "$P" -u emit.py seed/plans/factor.npz frozen_replay frozen_plans seed/plans
    "$P" - <<'PY'
from pathlib import Path
import json,hashlib
old=json.load(open('seed/best.receipt.json'))['sha256']['submission.npz']
assert hashlib.sha256(Path('frozen_replay/submission.npz').read_bytes()).hexdigest()==old
print('MATCH: exact numerical submission file from certified baseline')
PY
    "$P" -u negative.py frozen_replay
    bash fast_verify.sh qualify.py frozen_replay
    ;;
  emit|admit|full)
    source=plans
    if [[ "${1:-emit}" == full ]]; then solve; source=rebuilt; fi
    "$P" -u emit.py "$source/factor.npz" replay "$source"
    "$P" -u negative.py replay
    "$P" - <<'PY'
import hashlib,json
from pathlib import Path
m=json.load(open('best.receipt.json'))['sha256']
for f,h in m.items():
    assert hashlib.sha256((Path('replay')/f).read_bytes()).hexdigest()==h,f
print('MATCH: 16 fresh files equal the official-run manifest')
PY
    if [[ "${1:-emit}" != emit ]]; then bash fast_verify.sh qualify.py replay; fi
    ;;
  masks)
    build
    "$P" -u dense.py
    "$P" -u omission.py masks2 6,8,10 3072 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14
    for d in 6 8 10; do "$P" -u emit.py proto_plans/factor.npz "thin$d" "masks2/d$d"; done
    "$P" -u omission.py masks_extra 7,9 3072 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14
    for d in 7 9; do "$P" -u emit.py proto_plans/factor.npz "thin$d" "masks_extra/d$d"; done
    ;;
  *) echo "Use emit, solve, admit, full, fixed or masks"; exit 2 ;;
esac
