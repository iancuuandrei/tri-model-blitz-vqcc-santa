# SPDX-License-Identifier: Apache-2.0
"""Cache states() and check SAT min-AND counts for w21_from_w20 and width=22 frames."""
import time, numpy as np
from pathlib import Path
from prefixwidth import states
from minand_struct import solve_cegar, blocks_allowed

cache = Path(__file__).resolve().parent / 'states_cache.npz'
if cache.exists():
    z = np.load(cache)
    v = z['v']
    acc = {t: z[f'acc_{t}'] for t in range(11, 19)}
    signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
else:
    v, acc, signs = states()
    np.savez(cache, v=v, **{f'acc_{t}': acc[t] for t in range(11, 19)}, **{f'signs_{t}': signs[t] for t in range(11, 19)})
    print('Saved states_cache.npz', flush=True)

B = [v >> i & 1 for i in reversed(range(7))]

def try_sat(name, cols, target, ks):
    pats = {}
    for idx in range(len(target)):
        key = tuple(int(c[idx]) for c in cols)
        pats[key] = (int(target[idx]),)
    for k in ks:
        t0 = time.time()
        prog, used = solve_cegar(pats, len(cols), 1, k, 'cadical195')
        dt = time.time() - t0
        print(f'{name:16s} n={len(cols)} keys={len(pats):3d} k={k}: {"SAT" if prog else "UNSAT"} ({dt:.2f}s, {used} rows)', flush=True)
        if prog:
            print('  prog:', prog, flush=True)
            return k, prog
    return None, None

# Test w21 = 1 - signs[12] from (v[6..0], w20 = 1 - signs[11])!
# Try k=8, 7, 6 (top-down so we get SAT fast first!)
for k in (8, 7, 6):
    res, _ = try_sat('w21_from_w20', B[:7] + [1 - signs[11]], 1 - signs[12], [k])
    if res is None:
        break
