"""Synthesize RECOVER c1 below 8.00 T using work_cr/minand_struct.py + cadical195!
Tests:
  1. Joint (base6, diff6) on 6 inputs (58 patterns!) at k=5, 6 -> +1 (L6 & diff) = 6.00 or 7.00 T (-1.50..-2.50 T vs 8.50 T!)
  2. Direct c1 on 7 inputs (113 reachable patterns!) at k=6, 7 -> 6.00 or 7.00 T (-1.50..-2.50 T vs 8.50 T!)
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
import numpy as np
from folded import correction
from minand_struct import solve_cegar, evaluate

h = correction()
d = np.load("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/tmp/root.npz")
P = np.unique(d['p'])
T_old = P >> 7; ht = h[T_old + 2048]
N_reg = 2 * P + ht; L_new = (N_reg >> 1) & 127; T_new = N_reg >> 8
C_val = T_new - T_old
c0 = C_val & 1; c1 = (C_val >> 1) & 1; ln6 = (L_new >> 6) & 1
s_new = (T_new >> 11) & 1
zn = [((T_new >> (10 - k)) & 1) ^ s_new for k in range(5)]

# Exact reachable 113-pattern table on (z0, z1, z2, z3, z4, L6, c0) -> c1
full7 = {}
base6 = {}
for i in range(len(P)):
    x7 = (int(zn[0][i]), int(zn[1][i]), int(zn[2][i]), int(zn[3][i]), int(zn[4][i]), int(ln6[i]), int(c0[i]))
    y = int(c1[i])
    if x7 in full7: assert full7[x7] == (y,)
    else: full7[x7] = (y,)
    x6 = x7[:5] + (x7[6],)
    if x7[5] == 0:
        base6[x6] = (y,)

# Build joint 2-output 6-input table (base6, diff6) where diff6 is defined wherever BOTH L6=0 and L6=1 occur!
joint6 = {}
for x6 in sorted(set(x[:5] + (x[6],) for x in full7)):
    x0 = x6[:5] + (0, x6[5])
    x1 = x6[:5] + (1, x6[5])
    if x0 in full7 and x1 in full7:
        b = full7[x0][0]; df = b ^ full7[x1][0]
        joint6[x6] = (b, df)
    elif x0 in full7:
        # L6=1 never occurs -> diff is don't-care! Wait: minand_struct requires complete output tuples,
        # so first solve on the 55 paired points, or assign diff=0 on unpaired (check count!)
        pass

unpaired_0 = [x6 for x6 in base6 if (x6[:5] + (1, x6[5])) not in full7]
unpaired_1 = [x[:5] + (x[6],) for x in full7 if x[5] == 1 and (x[:5] + (0, x[6])) not in full7]
print(f"full7={len(full7)}, base6={len(base6)}, paired6={len(joint6)}, unpaired_L0={len(unpaired_0)}, unpaired_L1={len(unpaired_1)}", flush=True)

# 1. Check joint (base, diff) on paired6 (only 55 points, 6 inputs!) at k=5 and k=6!
# Wait: also include unpaired_0 (base fixed, diff=0) and unpaired_1 (base=0, diff=y1) -> try paired6 first as lower bound, then full 6-var!
full6_zero = dict(joint6)
for x6 in unpaired_0: full6_zero[x6] = (base6[x6][0], 0)
for x6 in unpaired_1:
    y1 = full7[x6[:5] + (1, x6[5])][0]
    full6_zero[x6] = (y1, 0)  # base = y1, diff = 0 (since L6=0 doesn't occur!)

for label, tbl in [("paired6 (55 pts)", joint6), ("full6 (all 60 pts, diff=0 on unpaired)", full6_zero)]:
    for k in (5, 6):
        t0 = time.time()
        # With 5 clean wires in RECOVER: gates 0..4 any DAG, gate 5 (if k=6) reads 0..4!
        allow = {i: set(range(min(i, 5))) for i in range(k)}
        prog, nu = solve_cegar(tbl, 6, 2, k, 'cadical195', start=36, add=10, seed=1, allowed=allow)
        dt = time.time() - t0
        print(f"[{label}] k={k}: {'SAT' if prog else 'UNSAT'} (used={nu}, {dt:.2f}s)", flush=True)
        if prog:
            print("  PROG:", prog, flush=True)
            break

# 2. Check base6 ALONE at k=3 (just to verify!)
t0 = time.time()
prog, nu = solve_cegar(base6, 6, 1, 3, 'cadical195', start=32, add=8, seed=1, allowed={0:set(), 1:{0}, 2:{0,1}})
print(f"[base6 alone] k=3: {'SAT' if prog else 'UNSAT'} (used={nu}, {time.time()-t0:.2f}s)", flush=True)
if prog: print("  PROG:", prog, flush=True)

# 3. Direct 7-input c1 at k=6 and k=7!
for k in (6, 7):
    t0 = time.time()
    allow = {i: set(range(min(i, 5))) for i in range(k)}
    prog, nu = solve_cegar(full7, 7, 1, k, 'cadical195', start=48, add=12, seed=1, allowed=allow)
    dt = time.time() - t0
    print(f"[direct full7 c1] k={k}: {'SAT' if prog else 'UNSAT'} (used={nu}, {dt:.2f}s)", flush=True)
    if prog:
        assert all(evaluate(prog, 7, a) == b for a, b in full7.items())
        print("  PROG:", prog, flush=True)
        break
