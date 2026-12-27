#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# scope.sh sets D:-resident paths, external Kickmix and NumPy, and thread caps.
set -euo pipefail
member="${1:-dqi.kmb}"
dir="${2:-receipts}"
draw=${3:-0}
case "$draw" in 0|1|2) ;; *) exit 2 ;; esac
if [[ "${DQI_MEMORY_SCOPE:-0}" != 1 ]]; then
    test -f tmp/extent.so || gcc -O2 -Wall -Wextra -shared -fPIC spill.c -o tmp/extent.so -l:libjemalloc.so.2
    exec systemd-run --user --scope -q -p MemoryMax=2944M -p MemoryHigh=2840M env DQI_MEMORY_SCOPE=1 bash "$0" "$member" "$dir" "$draw"
fi
python -B - "$member" "$dir" <<'PY'
from validate import *
p=Path(sys.argv[1]);d=Path(sys.argv[2])
s=json.loads((d/'sweep.json').read_text())
assert s['sha256']==json.loads(p.with_suffix('.resources.json').read_text())['sha256'] and s['errors']==0 and s['shots']==307200 and s['mean_cost']<310479000000
for i in range(3):
    for tool in ('engine','kmbsim'):
        a=json.loads((d/f'{tool}-{i}.json').read_text())
        assert a['salt']==SALTS[i] and a['circuit_sha256']==s['sha256']
        assert a['value_errors']==a['phase_errors']==0
PY
group="/sys/fs/cgroup$(cut -d : -f 3 /proc/self/cgroup)"
test "$(cat "$group/memory.max")" = 3087007744
cat "$group/memory.max" > "$dir/cgroup-$draw-max-bytes.txt"
trap 'cat "$group/memory.peak" > "$dir/cgroup-$draw-peak-bytes.txt"; cat "$group/memory.events" > "$dir/cgroup-$draw-events.txt"' EXIT
# Each draw is run in series by the caller. validate.py passes max_workers=2 to
# official.verify(), and checks the untouched verifier and .so against SHA-256.
/usr/bin/time -v -o "$dir/official-$draw-rss.txt" bash heap.sh python -Bu validate.py official "$member" "$dir" --threads 2 --draws "$draw"
