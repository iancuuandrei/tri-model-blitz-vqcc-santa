#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
ulimit -v 2936012
folder=$1
shift
read -r b n < <("$VQ_PYTHON" -B -c 'import numpy as np,sys; f=np.load(sys.argv[1]+"/submission.npz"); print(int(f["brot"]),len(f["angle_words"]))' "$folder")
export TMPDIR="$PWD"
if (( b >= 9 )); then
    g++ -O3 -march=native -std=c++20 -shared -fPIC solver/fast_meet.cc -o fast_meet.so
fi
if [[ "${1:-}" != --avx-only ]]; then
    "$VQ_PYTHON" -B -u serialize.py "$folder" "$@"
    "$VQ_PYTHON" -B -u prove.py "$folder"
fi
g++ -O3 -std=c++20 -mavx512f -DWORD_BITS="$b" -DADDR_COUNT="$n" prove512.cc -o "$folder.prove512"
"./$folder.prove512" "$folder.decoded" | tee "$folder.avx512.json"
"$VQ_PYTHON" -B - "$folder" <<'PY'
import sys,json
from pathlib import Path
name=sys.argv[1]
a,p=[json.loads(Path(name+'.'+f+'.json').read_text()) for f in ('avx512','proof')]
assert a['status']=='PASS' and a['ccx_per_pass']==p['ccx_per_pass']
assert p['negative_rejections']==240 and p['width']<=128
assert a['valid_addresses']==p['loaders'][0]['addresses']
PY
