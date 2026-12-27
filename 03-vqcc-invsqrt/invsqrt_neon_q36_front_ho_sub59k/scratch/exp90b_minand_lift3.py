"""ULTRA-FAST CEGAR using work_cr/minand_struct.py + cadical195 for:
  1. Direct RECOVER c1 on exact 113 reachable T_new patterns (K=6, 7 -> saves -1.50..-2.50 T!)
  2. 1-CARRY ZERO-RECOVER HO lift3 (b1, b2, b3) on exact 114 unified patterns (K=5, 6, 7, 8 -> saves -5..-10 T!)
  3. b3 alone (K=3) and (b3, b2) jointly (K=4, 5) to guide modular decomposition!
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
T_old = P >> 7; L = P & 127; ht = h[T_old + 2048]
N_reg = 2 * P + ht; L_new = (N_reg >> 1) & 127; T_new = N_reg >> 8
C_val = T_new - T_old; negC = (-C_val) & 15
c0 = C_val & 1; ln6 = (L_new >> 6) & 1
s_old = (T_old >> 11) & 1; s_new = (T_new >> 11) & 1
zo = [((T_old >> (10 - k)) & 1) ^ s_old for k in range(5)]
zn = [((T_new >> (10 - k)) & 1) ^ s_new for k in range(5)]

# Unified 114-point care set: inputs (c0, ln6, z0, z1, z2, z3, z4)
care_u = {}
care_new = {}
for is_new, zarr in [(False, zo), (True, zn)]:
    for i in range(len(P)):
        x = (int(c0[i]), int(ln6[i]), int(zarr[0][i]), int(zarr[1][i]), int(zarr[2][i]), int(zarr[3][i]), int(zarr[4][i]))
        val = (int((negC[i]>>1)&1), int((negC[i]>>2)&1), int((negC[i]>>3)&1), int((C_val[i]>>1)&1))
        if x in care_u: assert care_u[x] == val
        else: care_u[x] = val
        if is_new: care_new[x] = val

print(f"Unified care set: {len(care_u)} / 128 | T_new reachable: {len(care_new)} / 128", flush=True)

# 1. b3 on 6 bits (c0, ln6, z0..z3)
b3_tbl = {x[:6]: (v[2],) for x, v in care_u.items()}
for k in (3, 4):
    t0 = time.time()
    p, nu = solve_cegar(b3_tbl, 6, 1, k, 'cadical195', start=32, add=8, seed=1, allowed={i: set(range(i)) for i in range(k)})
    print(f"[b3 6-bit] k={k}: {'SAT' if p else 'UNSAT'} (used={nu}, {time.time()-t0:.2f}s)", flush=True)
    if p:
        print("  PROG:", p, flush=True); break

# 2. b2 on 7 bits
b2_tbl = {x: (v[1],) for x, v in care_u.items()}
for k in (3, 4, 5):
    t0 = time.time()
    p, nu = solve_cegar(b2_tbl, 7, 1, k, 'cadical195', start=40, add=10, seed=1, allowed={i: set(range(i)) for i in range(k)})
    print(f"[b2 7-bit] k={k}: {'SAT' if p else 'UNSAT'} (used={nu}, {time.time()-t0:.2f}s)", flush=True)
    if p:
        print("  PROG:", p, flush=True); break

# 3. Direct RECOVER c1 on 113 reachable T_new patterns (currently 8.00 T!)
# With 5 clean wires available in RECOVER: any DAG of k=6 or k=7 with <=5 temps + CCX into target!
c1_tbl = {x: (v[3],) for x, v in care_new.items()}
for k in (6, 7):
    # Note: last gate accumulates directly onto target via CCX, or last 2 gates if k=7!
    allow = {i: set(range(min(i, 5))) for i in range(k)}
    t0 = time.time()
    p, nu = solve_cegar(c1_tbl, 7, 1, k, 'cadical195', start=44, add=12, seed=1, allowed=allow)
    print(f"[c1 RECOVER direct 7-bit] k={k}: {'SAT' if p else 'UNSAT'} (used={nu}, {time.time()-t0:.2f}s)", flush=True)
    if p:
        assert all(evaluate(p, 7, a) == b for a, b in c1_tbl.items())
        print("  PROG:", p, flush=True); break

# 4. Joint 1-carry lift3 (b1, b2, b3) on 114 unified patterns!
# With 6 clean wires at LIFT: we can compute up to 6 gates on 6 clean wires (or 7 gates if 1 gate is CCX'd into an output!).
all_tbl = {x: (v[0], v[1], v[2]) for x, v in care_u.items()}
for k in (6, 7, 8):
    allow = {i: set(range(i)) for i in range(k)}
    t0 = time.time()
    p, nu = solve_cegar(all_tbl, 7, 3, k, 'cadical195', start=48, add=12, seed=1, allowed=allow)
    print(f"[lift3 JOINT 7-bit] k={k}: {'SAT' if p else 'UNSAT'} (used={nu}, {time.time()-t0:.2f}s)", flush=True)
    if p:
        assert all(evaluate(p, 7, a) == b for a, b in all_tbl.items())
        print("  PROG:", p, flush=True); break
