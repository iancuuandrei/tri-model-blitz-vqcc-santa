#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in a fresh extraction underneath the same VQCC project.
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" != --pinned ]]; then exec bash run.sh bash replay.sh --pinned "$@"; fi
shift
P="${VQ_PYTHON:-$HOME/opus55_venv/bin/python}"
export VQ_PYTHON="$P"
unset C4_OPTIMIZE
case "${1:-emit}" in
  rebuild)
    "$P" -c 'from build import build,words; words("guarded.npz"); build()'
    VQ_E38_PEEL=1 VQ_E38_BUDGET=17 VQ_E38_ANCHORS=3 VQ_E38_EARLY=27 \
        build/plan words.npy initial38_27 --no-wires --qubits 127 --engine 38 --k 0,1,5,7,11 > initial38_27.json
    ;&
  solve)
    g++ -std=c++20 -O2 -march=native -fPIC -shared -Ivendor/jakedamico-vqcc parity.cc -o parity.so
    "$P" -u window.py initial38_27 remake27
    "$P" -u chain.py remake616 616
    "$P" -u chain.py remake713 713
    C4_OPTIMIZE=1 "$P" -u -c 'import tail; assert tail.modify(9,753,"remake753")'
    "$P" assemble.py regenerated remake27 remake616 remake713 remake753
    "$P" - <<'PY'
from pathlib import Path
import numpy as np
for k in range(15):
    name=f'angle_k_{k}.plan'
    assert (Path('plans')/name).read_text()==(Path('regenerated')/name).read_text(),name
for key,v in np.load('plans/factor.npz').items():
    assert np.array_equal(v,np.load('regenerated/factor.npz')[key]),key
print('15 regenerated plans and all numerical entries match')
PY
    if [[ "${1:-}" == solve ]]; then exit 0; fi
    bash admit.sh regenerated_verified regenerated/factor.npz regenerated
    ;;
  emit) bash admit.sh replay plans/factor.npz plans ;;
  verify) bash fast_verify.sh qualify.py "${2:-best}" ;;
  screens)
    if [[ ! -f reference.npz && ! -f ../chem_astra_8_127_50/reference.npz ]]; then
        "$P" chem.py
    fi
    "$P" gauges.py
    "$P" plant.py
    ;;
  *) echo 'Use rebuild, solve, emit, verify or screens.' >&2; exit 2 ;;
esac
