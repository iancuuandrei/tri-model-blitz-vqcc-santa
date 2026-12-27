#!/usr/bin/env bash
set -euo pipefail

BIN_DIR="/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin"
ZIK_DIR="/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/zikuanqi-santa"
YES_DIR="/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/yeshenyue-santa"
mkdir -p "$BIN_DIR"

echo "=== [1/2] Compiling zikuanqi-santa C++ engines (g++ -O3 -march=native) ==="
(
  cd "$ZIK_DIR/vendor/slow_cooling"
  g++ -O3 -march=native -std=c++20 -pthread gcg.cpp -o "$BIN_DIR/gcg"
  ln -sf gcg "$BIN_DIR/anneal"
) &
P1=$!

g++ -O3 -march=native -std=c++17 -pthread "$ZIK_DIR/vendor/triwalk/triwalk.cpp" -o "$BIN_DIR/triwalk" &
P2=$!

g++ -O3 -march=native -std=c++17 -pthread "$ZIK_DIR/vendor/hyperwalk/hyperwalk.cpp" -o "$BIN_DIR/hyperwalk" &
P3=$!

g++ -O3 -march=native -std=c++17 -pthread "$ZIK_DIR/vendor/lns/lns.cpp" -o "$BIN_DIR/lns" &
P4=$!

wait $P1 $P2 $P3 $P4
echo "zikuanqi core 4 compiled OK!"

# Also compile rb_wrs from zikuanqi-santa/vendor/hyperwalk/
g++ -O3 -march=native -std=c++17 -pthread "$ZIK_DIR/vendor/hyperwalk/rb_wrs.cpp" -o "$BIN_DIR/rb_wrs"
echo "zikuanqi rb_wrs compiled OK!"

echo "=== [2/2] Compiling yeshenyue-santa C++ engines (rebuild, dual, chain) ==="
python3 - "$YES_DIR" "$BIN_DIR" << 'PYEOF'
import subprocess, sys
from pathlib import Path

yes_dir = Path(sys.argv[1])
bin_dir = Path(sys.argv[2])

source = (yes_dir / 'src/triwalk.cpp').read_text(encoding='utf8')
source = source[:source.index('    int mark[MV]')] + '};\n'
headers = 'algorithm array bit cassert chrono cmath cstdint cstdlib cstring iostream memory queue set stdexcept string vector'
source = source.replace('#include <bits/stdc++.h>', '\n'.join(f'#include <{h}>' for h in headers.split()))
start = source.index('static bool CPU_CLOCK')
stop = source.index('struct Rng')
source = source[:start] + '''static double now() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
''' + source[stop:]
source = source.replace('MV = 512', 'MV = 1024').replace('MT = 1 << 14', 'MT = 1 << 15')
source = source.replace('rebuildPairs(); zeroed.clear();', 'zeroed.clear();')
source = source.replace('void delFull(int s) { pairs<false>(val[s]); delLight(s); }', 'void delFull(int s) { delLight(s); }')
source = source.replace('pairs<false>(val[s]); delLight(s);', 'delLight(s);')

procs = []
for name in ('rebuild', 'dual', 'chain'):
    code = source + (yes_dir / f'src/{name}.cpp').read_text(encoding='utf8')
    out_path = bin_dir / name
    flags = ['g++', '-x', 'c++', '-std=c++20', '-O3', '-march=native', '-mtune=native',
             '-flto=1', '-funroll-loops', '-fno-rtti', '-pthread', '-o', str(out_path), '-']
    p = subprocess.Popen(flags, stdin=subprocess.PIPE)
    p.stdin.write(code.encode('utf8'))
    p.stdin.close()
    procs.append((name, p))

for name, p in procs:
    rc = p.wait()
    if rc != 0:
        raise SystemExit(f"Failed compiling yeshenyue {name}: rc={rc}")
    print(f"yeshenyue {name} compiled OK -> {bin_dir / name}", flush=True)
PYEOF

echo "=== ALL SANTA BINARIES BUILT ==="
ls -lh "$BIN_DIR"
