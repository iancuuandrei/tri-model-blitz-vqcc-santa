#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
gcc -O2 -Wall -Wextra -shared -fPIC spill.c -o tmp/extent.so -l:libjemalloc.so.2
systemd-run --user --scope -q -p MemoryMax=2944M -p MemoryHigh=2840M /usr/bin/time -v -o receipts/depth2-rss.txt bash heap.sh python -Bu -c 'import kickmix as km
print("loading")
c=km.Circuit.from_file("dqi.kmb",format="kmb")
print("circuit",len(c))
d=c.reaction_depth()
print("reaction depth",d)
assert d==38994'
