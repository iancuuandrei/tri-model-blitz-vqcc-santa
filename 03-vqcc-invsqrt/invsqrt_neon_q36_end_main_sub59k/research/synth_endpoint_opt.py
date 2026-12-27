# SPDX-License-Identifier: Apache-2.0
"""Test A: Fast SAT synthesis of endpoint digits/undigits with exact ancilla budgets + factored w21!"""
import time, numpy as np
from pathlib import Path
from minand_struct import solve_cegar, blocks_allowed
from prefix import compact, anf

z = np.load(Path(__file__).resolve().parent / 'states_cache.npz')
v = z['v']
signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
B = [v >> i & 1 for i in range(7)] # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

def sat(name, cols, tgt, k, allowed=None):
    pats = {}
    for i in range(len(tgt)):
        pats[tuple(int(c[i]) for c in cols)] = (int(tgt[i]),)
    t0 = time.time()
    prog, used = solve_cegar(pats, len(cols), 1, k, 'cadical195', allowed=allowed)
    print(f'{name:30s} n={len(cols)} keys={len(pats):3d} k={k} allow={allowed is not None}: {"SAT" if prog else "UNSAT"} ({time.time()-t0:.2f}s)', flush=True)
    if prog:
        print('  ', prog, flush=True)
    return prog

# 1. w23 (currently 5 T with 1 temp): can it be 4 gates with 1 internal gate (allowed={0:set(), 1:{0}, 2:{0}, 3:{0}}) -> 4 T!!
allow_1temp_4 = {0: set(), 1: {0}, 2: {0}, 3: {0}}
sat('w23_1temp_k4', [B[6], B[5], B[4], B[3], B[2], w[22]], w[23], 4, allowed=allow_1temp_4)
# Also 1-temp 4-gate with chain g0 -> g1, g2/g3 use g0? No, if g1 is output-only (D), g0 stays in h! That IS allow_1temp_4!
# Wait: also allow g1 to be computed into z (S), then E(g0), then g2, g3? No, g2 can't read g1 if g3 also writes z.
# What about q19 (currently 5 T with 1 temp): check 1-temp 4-gate!
sat('q19_1temp_k4', [B[3], w[21], w[22], w[23], w[24], w[25]], B[4], 4, allowed=allow_1temp_4)

# 2. q18 (currently 7 T with 2 temps via shear!): check 6-gate blocks_allowed(6) -> 6 T with 2 temps!!
sat('q18_2temp_k6', [B[2], w[20], w[21], w[22], w[23], w[24], w[25]], B[3], 6, allowed=blocks_allowed(6))
# Also check q18 with 5 gates (unrestricted first, or blocks_allowed(5))
sat('q18_2temp_k5', [B[2], w[20], w[21], w[22], w[23], w[24], w[25]], B[3], 5, allowed=blocks_allowed(5))

# 3. w22 (restore_top currently 6.5 T with 2 temps): check 6-gate blocks_allowed(6) -> 6.0 T!!
sat('w22_2temp_k6', [B[6], B[5], B[4], B[3], B[2], B[1], w[21]], w[22], 6, allowed=blocks_allowed(6))
sat('w22_2temp_k5', [B[6], B[5], B[4], B[3], B[2], B[1], w[21]], w[22], 5, allowed=blocks_allowed(5))

# 4. Factored w21(v, w20) = g0(v) ^ (w20 & g1(v))!
w20 = w[20]; w21 = w[21]
g0 = {}; g1 = {}
for i in range(len(v)):
    vi = int(v[i]); a = int(w20[i]); b = int(w21[i])
    if a == 0: g0[vi] = b
    else: g1[vi] = b
both = [vi for vi in range(128) if vi in g0 and vi in g1]
bv = np.array(both, np.int64)
by = np.array([g0[vi] ^ g1[vi] for vi in both], np.int64)
Bboth = [(bv >> i) & 1 for i in range(7)]
print(f'\n=== w21 factored: both={len(both)}, diff={int(by.sum())} ===', flush=True)
# Check SAT for g1(v) on 63 care keys!
for k in (5, 4, 3):
    if not sat('w21_g1', Bboth, by, k): break
# Also check g0(v) on all v where a=0 (or a=1 if g1=0)
# Wait: for v in only1, g0(v) = g1_val(v) ^ g1_fn(v), so g0 depends on choice of g1 on only1!
# Just check raw g0 on v where a=0 (size len(g0))
v0 = np.array(sorted(g0.keys()), np.int64)
y0 = np.array([g0[vi] for vi in v0], np.int64)
Bv0 = [(v0 >> i) & 1 for i in range(7)]
print(f'g0 care keys = {len(v0)}, deg = {max(map(len, anf(Bv0, y0, 7)))}', flush=True)
for k in (6, 5):
    if not sat('w21_g0', Bv0, y0, k): break
