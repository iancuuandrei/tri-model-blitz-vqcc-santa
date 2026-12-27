# SPDX-License-Identifier: Apache-2.0
"""Check if ANY MAIN tail improvement or observable(y,k) wrap change makes 32 rotations feasible!"""
import numpy as np, math
from scipy.optimize import linprog
from numeric import frontend, reference, main
from folded import correction
from exception import adjust, offset
from router import observable
from angles import WITNESS

# Build a strong representative subset (~40,000 points including WITNESS, small x, worst regions of every k!)
rng = np.random.default_rng(2026)
parts = [np.array(WITNESS, np.int64), np.arange(1, 2048, dtype=np.int64)]
for k_exp in range(0, 8):
    lo = max(1, 1 << (20 - 2 * k_exp))
    hi = min(3133452, (1 << (22 - 2 * k_exp)) - 1)
    if lo <= hi:
        parts.append(rng.integers(lo, hi + 1, min(6000, hi - lo + 1)))
        # Also dense near top of each k band (where tol/lsb is smallest ~2.0!)
        parts.append(np.arange(max(lo, hi - 1500), hi + 1, dtype=np.int64))
x = np.unique(np.concatenate(parts))
x = x[(x >= 1) & (x <= 3133452)]
print(f'Testing on {len(x)} targeted inputs (including all band tops & WITNESS)...', flush=True)

k, q, p = adjust(x, *frontend(x))
u = 2 * p + correction()[(p >> 7) + 2048]
t_ref, tol = reference(x)
off_ang = offset(x).astype(np.uint64) << np.uint64(61)

def main_custom(q, u, mode='base'):
    d = 2 * q + 1
    a = (1 << 27) + u
    if mode == 'exact_round':
        # exact round((2^27 + u) * 2^7 / d) -> wait: check scale of y!
        # In main(), y has 25 bits = floor((2^27 + u)*2^8 / (2*d))? Let's verify exact quotient:
        return ((a << 7) + (d >> 1)) // d
    if mode == 'exact_floor':
        return (a << 7) // d
    h = a // (2 * d)
    v = a - (2 * h + 1) * d
    y = 2 * h + (v >= 0).astype(np.int64)
    ref = np.zeros_like(v)
    for j in range(1, 8):
        s = (v < 0).astype(np.int64)
        hi = (d >> (j - 1)) & 1
        low_b = (d >> max(0, j - 2)) & 1
        if j == 2: ref = s.copy()
        if j == 1: c = s
        elif j == 2: c = 1 - s
        elif j < 5: c = np.where(s == ref, low_b, hi)
        elif j == 5: c = hi | (s ^ ref ^ low_b)
        elif j == 6: c = hi
        else: c = (d >> 7) & 1
        pos = 1 if (j == 7 and mode == 'base') else 0
        if mode == 'exact_tail':
            # exact non-restoring step (no truncation of d)
            v = 2 * v - (1 - 2 * s) * d
            y = y * 2 + (v >= 0).astype(np.int64)
        else:
            val = v - (1 - 2 * s) * (((d >> (j + pos)) + c) << pos)
            b = 1 << (10 - j - 1)
            v = ((val + b) & (2 * b - 1)) - b
            y = y * 2 + (v >= 0).astype(np.int64)
    return y

def solve_lp(w, cols_idx, label):
    # Maximize m s.t. |err + bias + A @ d| <= tol - m (free bias, free d on cols_idx)
    # Use iterative cutting-plane (exact on all len(x) points in < 1s!)
    err = ((w.astype(np.uint64) << np.uint64(28)) + off_ang - t_ref).view(np.int64).astype(np.float64)
    # Wait: if we drop col 0 (rot 0), we ALSO drop bit 0's base weight (1<<28)!
    if 0 not in cols_idx:
        err -= ((w & 1).astype(np.float64)) * float(1 << 28)
    A_full = ((w[:, None] >> np.array(cols_idx, dtype=np.int64)) & 1).astype(np.float64)
    # Add bias column (free constant phase shift, 0 T!)
    A_full = np.column_stack([A_full, np.ones(len(x), dtype=np.float64)])
    ncols = A_full.shape[1]
    # Start with 500 points + cutting planes
    act = np.linspace(0, len(x) - 1, 600, dtype=int)
    for it in range(15):
        Aa = A_full[act]; ea = err[act]; ta = tol[act].astype(np.float64)
        # variables: [d_0..d_{ncols-1}, m], minimize -m
        c_obj = np.zeros(ncols + 1); c_obj[-1] = -1.0
        # Aa @ d + m <= ta - ea  and  -Aa @ d + m <= ta + ea
        Aub = np.vstack([np.column_stack([Aa, np.ones(len(act))]), np.column_stack([-Aa, np.ones(len(act))])])
        bub = np.concatenate([ta - ea, ta + ea])
        bounds = [(None, None)] * (ncols + 1)
        res = linprog(c_obj, A_ub=Aub, b_ub=bub, bounds=bounds, method='highs')
        assert res.success, res.message
        sol = res.x[:ncols]; m_val = res.x[-1]
        pred = err + A_full @ sol
        slacks = tol.astype(np.float64) - np.abs(pred)
        worst_idx = np.argsort(slacks)[:80]
        min_sl = slacks[worst_idx[0]]
        if min_sl >= m_val - 10.0:
            # Show which k values are tight!
            tight = np.flatnonzero(slacks <= min_sl + 1e7)
            ks_tight = sorted(set(k[tight].tolist()))
            worst_x = int(x[worst_idx[0]]); worst_k = int(k[worst_idx[0]])
            print(f'  {label:30s}: margin = {min_sl:>14.1f}  (worst x={worst_x}, k={worst_k}, tight ks={ks_tight})')
            return min_sl
        act = np.unique(np.r_[act, worst_idx])
    print(f'  {label:30s}: did not converge')
    return None

# Verify exact_tail vs base first
y_base = main_custom(q, u, 'base')
y_j7 = main_custom(q, u, 'j7_exact')
y_et = main_custom(q, u, 'exact_tail')
y_er = main_custom(q, u, 'exact_round')
print(f'max |y_j7 - y_base| = {int(np.max(np.abs(y_j7 - y_base)))}, max |y_et - y_base| = {int(np.max(np.abs(y_et - y_base)))}, max |y_er - y_et| = {int(np.max(np.abs(y_er - y_et)))}')

for nm, yv in [('base (#44)', y_base), ('j7_exact (+2T)', y_j7), ('exact_tail', y_et), ('exact_round', y_er)]:
    w = observable(yv, k)
    solve_lp(w, list(range(33)), f'{nm} R=33')
    solve_lp(w, list(range(1, 33)), f'{nm} R=32 (drop j=0)')
    # Also test R=32 with NO wrap bits (w = y << k) and with w = (y << k) | (y & 1)*((1<<k)-1)
    if nm in ('base (#44)', 'j7_exact (+2T)', 'exact_round'):
        w_nowrap = yv << k
        solve_lp(w_nowrap, list(range(1, 33)), f'{nm} R=32 nowrap')
