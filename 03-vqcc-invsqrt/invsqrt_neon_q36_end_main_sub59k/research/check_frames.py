# SPDX-License-Identifier: Apache-2.0
"""Check min-AND complexity of width=23, width=22 prefix frames and w21 recovery."""
import time
from prefixwidth import states
from minand_struct import solve_cegar

v, acc, signs = states()
B = [v >> i & 1 for i in reversed(range(7))]

def test_fn(name, cols, target, ks):
    pats = {}
    for idx in range(len(target)):
        key = tuple(int(c[idx]) for c in cols)
        val = (int(target[idx]),)
        if key in pats:
            assert pats[key] == val, f'{name} conflict!'
        pats[key] = val
    for k in ks:
        t0 = time.time()
        prog, used = solve_cegar(pats, len(cols), 1, k, 'cadical195')
        dt = time.time() - t0
        status = 'SAT' if prog else 'UNSAT'
        print(f'{name:16s} n={len(cols)} keys={len(pats):3d} k={k}: {status:5s} ({dt:.2f}s, {used} rows)', flush=True)
        if prog:
            print('  prog:', prog, flush=True)
            return k, prog
    return None, None

print('=== WIDTH 23 FRAMES ===', flush=True)
for t, nb, term in [(16, 4, False), (15, 5, False), (14, 5, False), (13, 5, False), (12, 6, True)]:
    high = (acc[t] >> 22) & 1
    val = signs[t+1] if term else (signs[t+1] ^ signs[t])
    test_fn(f'w23_t{t}', B[:nb] + [high], val, [3, 4, 5, 6])

print('=== W21 FROM (v[0..6], w20) ===', flush=True)
test_fn('w21_from_w20', B[:7] + [1 - signs[11]], 1 - signs[12], [5, 6, 7])
