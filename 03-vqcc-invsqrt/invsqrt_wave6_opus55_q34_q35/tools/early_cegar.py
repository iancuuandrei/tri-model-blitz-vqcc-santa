# SPDX-License-Identifier: Apache-2.0
"""Minimal AND counts (exact, SAT/CEGAR, vendor solver) for the early BM digits as functions of (v, next digit)."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'base_astra'))
sys.path.insert(0, os.path.join(HERE, '..', 'base_astra', 'vendor'))
from invsqrt_fk_minand_sb import solve_cegar
T = json.load(open(os.path.join(HERE, '..', 'analysis', 'early_tables.json')))
out = {}
names = sys.argv[1:] or ['y24|chain', 'y23|chain', 'y22|chain', 'y21|chain', 'y20|chain', 'y21|y19']
for name in names:
    tab = T[name]
    pats = {}
    for key, val in tab.items():
        key = int(key)
        bits = tuple((key >> 1 >> i) & 1 for i in range(7)) + (key & 1,)
        pats[bits] = (val,)
    t0 = time.time()
    for k in range(0, 16):
        prog, _ = solve_cegar(pats, 8, 1, k, 'cadical195')
        if prog is not None:
            break
    print(f'{name}: care {len(pats)}  min ANDs {k}  ({time.time() - t0:.1f}s)', flush=True)
    out[name] = dict(k=k, prog=prog)
    json.dump(out, open(os.path.join(HERE, '..', 'analysis', 'early_cegar_' + name.replace('|', '_') + '.json'), 'w'), indent=1)
