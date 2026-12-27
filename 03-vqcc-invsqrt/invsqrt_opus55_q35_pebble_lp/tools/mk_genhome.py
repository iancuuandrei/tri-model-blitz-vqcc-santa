#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Lay out the V155 generator (Apache-2.0 public generator in the pinned source archive) as the author's home tree
under analysis/genhome, <HOME> replaced (same layout as the archive's gen_m9.py, for native in-process runs)."""
import shutil, sys
from pathlib import Path
W = Path(__file__).resolve().parents[1]
G = W / 'src_v155/isr_source/repo/experiments/isr/iterations/758_isr_leader_public/public_generator/invsqrt'
M9 = W / 'src_v155/isr_source/repo/experiments/isr/iterations/769_isr_764_m9form/package/build/m9form.json'
H = W / 'analysis/genhome'
if H.exists():
    shutil.rmtree(H)
s18 = H / 'qcc/ws/invsqrt_fc/s18'
for src, dst in ((G / 'src_s18_srcM', s18 / 'srcM'), (G / 'cfg', s18 / 'cfg'),
                 (G / 'data/r59b0', H / 'qcc/ws/invsqrt_fc/best/r59b0'), (G / 'tools', H / 'Quantum/tools'),
                 (G / 'prog', H / 'prog')):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
(s18 / 'cub').mkdir(parents=True, exist_ok=True)
(s18 / 'cub/m9dev.json').write_bytes(M9.read_bytes())
hs = str(H).replace('\\', '/')
n = 0
for p in H.rglob('*'):
    if p.is_file():
        b = p.read_bytes()
        if b'<HOME>' in b:
            p.write_bytes(b.replace(b'<HOME>', hs.encode()))
            n += 1
print('genhome at', hs, 'files patched', n)
