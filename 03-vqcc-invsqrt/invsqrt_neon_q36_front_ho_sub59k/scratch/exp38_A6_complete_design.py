"""Complete exact analysis of A = 6 (and A = 5!) HO split on all 3,133,452 legal inputs:
1. Check exact truth table & minimal AND count of `lift_neg6(c0, c1, z0, z1, z2, z3)` -> (h0, h1, h2)
   for -delta6 in [-16, +1] (5 signed bits: c0, c1, h0, h1, h2)!
2. Check exact RECOVER6 (`carry[1]` at A = 6) support & care set!
3. Check if A = 5 (`L = P[:5]`) is feasible with 2 carry bits + k folded bits!
4. Check EXACT Toffoli count of `FIVE` at A = 6 (`84.50` T vs `95.50` T = `-11.00` T!) + `LIFT6` + `RECOVER6`!
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
import numpy as np
from exception import adjust_pre_div2
from folded import correction
from pysat.solvers import Solver

x = np.arange(1, 3133453, dtype=np.int64)
k_route, q_in, P, D_in, _ = adjust_pre_div2(x)
h_cor = correction()
C = h_cor[(P >> 7) + 2048]
u = 2 * P + C

# === CHECK A = 6 ===
# In A = 6: L = P[:6] (bits 0..5 of P), T = P[6:] (bits 6..18 of P, 13 bits: T[0]=P[6] .. T[12]=P[18]=sign).
# Note: in work_cr, low_words added (C_low_units + bias_const) into P[:7] + [c0, c1].
# Specifically, u = 2*P + C, where bit 0 of u is slot = carry[0] ^ T_after[0]?
# WAIT A SECOND!! CHECK BIT 0 OF u (`C & 1`)!!
# In hsearch.py: `h ^= (h ^ t ^ phase) & 1`, where `t = P >> 7` (`T[0]` of A=7 = `P[7]`)!
# So `u & 1 == C & 1 == P[7] & 1` (since `2*P` is even!).
# Wait: in folded.py line 264: `slot = carry[0]; c.cx(T[0], slot)` -> `slot = carry[0] ^ T_after[0]`!
# WHY did `carry[0] ^ T_after[0]` equal `P[7]`?!
# Because `T_after[0] = (T_before[0] + carry[0]) & 1` (Wait: LIFT_ADD adds `carry[0]` into `T[0]`,
# flipping `T_before[0]` by `carry[0]`!! So `T_after[0] ^ carry[0] == T_before[0] == P[7]`!!).
# OH!! GENIUS!!
# At A = 6: `T_before[0]` is `P[6]`, and `T_before[1]` is `P[7]`!
# If `slot = carry[0] ^ T_after[0]`, then `slot` would be `P[6]` instead of `P[7]`!!
# CHECK: DOES `slot = P[6]` vs `slot = P[7]` WORK?!
# Wait: `slot` is ONLY bit 0 of `u = 2*P + C` (`±1` in `U`, i.e., `u & 1`)!
# In `work_cr`, `u & 1` was `P[7]`, which gave margin `71,998,893`!
# WAIT: Even better, at A = 6, `T_after[1] = P[7] ^ carry[1] ^ (P[6] & carry[0])`!
# Or just check LP margin if `u & 1 = P[6]` (OR keep `u` 100% bit-exact by setting `phase` or checking `slot`!)!

# First let's check BOTH:
# (a) Exact `lift_neg6` truth table for -delta6 in [-16, +1] (bits h0, h1, h2 = bits 2, 3, 4 of (-delta6) & 31)!
delta6 = (u >> 7) - (P >> 6)
vals, cnts = np.unique(delta6, return_counts=True)
print("A=6 delta6 distribution:")
for v, cnt in zip(vals, cnts):
    print(f"  delta6 = {v:+3d}: {cnt:7d}")

# Remember in work_cr/folded.py:
#   `c.cx(carry[0], carry[1])` turns `(c0, c1)` into `(-c_low)` low 2 bits?
#   Wait: `-x = (~x) + 1`, so for 2 bits `(c0, c1)`: `(-c) mod 4` has bit 0 = `c0`, bit 1 = `c0 ^ c1`!!
#   YES!! Look at folded.py line 251: `c.cx(carry[0], carry[1])` transforms `(c0, c1)` -> `(c0, c0^c1)` = low 2 bits of `-delta`!!
#   And `lift_neg` outputs the upper bits of `-delta` directly from `(c0, c1, z0..z_{k-1})`!
#   Let's check exact care set of `(h0, h1, h2)` = bits 2, 3, 4 of `(-delta6) & 31` as a function of `(c0, c1, z0, z1, z2, z3)`!
T_bef7 = (P >> 7) & 0xFFF
s_bef = (T_bef7 >> 11) & 1
c0 = delta6 & 1
c1 = (delta6 >> 1) & 1
# z0..z3 = fold(T, 4) = T_bef7 bits 7, 8, 9, 10 XOR s_bef (note: in folded.py fold(T,3) returns T[8],T[9],T[10] = bits 8,9,10!)
z0 = ((T_bef7 >> 7) & 1) ^ s_bef
z1 = ((T_bef7 >> 8) & 1) ^ s_bef
z2 = ((T_bef7 >> 9) & 1) ^ s_bef
z3 = ((T_bef7 >> 10) & 1) ^ s_bef

neg_d6 = (-delta6) & 31
h0 = (neg_d6 >> 2) & 1
h1 = (neg_d6 >> 3) & 1
h2 = (neg_d6 >> 4) & 1

# Build care dict for 6 inputs (c0, c1, z0, z1, z2, z3) -> (h0, h1, h2)
key6 = c0 | (c1 << 1) | (z0 << 2) | (z1 << 3) | (z2 << 4) | (z3 << 5)
care_h0, care_h1, care_h2 = {}, {}, {}
for k, a0, a1, a2 in zip(key6, h0, h1, h2):
    k = int(k)
    if k in care_h0:
        assert care_h0[k] == int(a0) and care_h1[k] == int(a1) and care_h2[k] == int(a2)
    care_h0[k] = int(a0); care_h1[k] = int(a1); care_h2[k] = int(a2)
print(f"\nA=6 lift_neg6 care set: {len(care_h0)} / 64 patterns!")
print(f"  h2 == 0 count (among keys): {sum(1 for v in care_h2.values() if v == 0)} / {len(care_h2)}")
# Print keys where h2 == 0!
print("  Keys with h2 == 0 (delta6 in {-1, 0}):")
for k, v in sorted(care_h2.items()):
    if v == 0:
        print(f"    c0={k&1} c1={(k>>1)&1} z0={(k>>2)&1} z1={(k>>3)&1} z2={(k>>4)&1} z3={(k>>5)&1} -> h0={care_h0[k]} h1={care_h1[k]} h2={v}")

# Check exact AND count for h2 ALONE, (h1, h2), and ALL THREE (h0, h1, h2) via PySAT!
def synth_multi(n_vars, care_list, K, max_conflicts=150000):
    xs = sorted(care_list[0].keys())
    n_out = len(care_list)
    nv = 0
    def new_var():
        nonlocal nv; nv += 1; return nv
    clauses = []
    def add_and(a, b):
        z = new_var()
        clauses.append([-z, a]); clauses.append([-z, b]); clauses.append([z, -a, -b])
        return z
    def add_xor2(a, b):
        z = new_var()
        clauses.append([-z, a, b]); clauses.append([-z, -a, -b])
        clauses.append([z, -a, b]); clauses.append([z, a, -b])
        return z
    def add_xor_list(vs):
        cur = vs[0]
        for v in vs[1:]: cur = add_xor2(cur, v)
        return cur

    L_var = [[new_var() for _ in range(1 + n_vars + g)] for g in range(K)]
    R_var = [[new_var() for _ in range(1 + n_vars + g)] for g in range(K)]
    O_var = [[new_var() for _ in range(1 + n_vars + K)] for _ in range(n_out)]

    for xv in xs:
        vals = [1] + [(xv >> b) & 1 for b in range(n_vars)]
        gvars = []
        for g in range(K):
            lt = [L_var[g][j] for j in range(1 + n_vars) if vals[j]]
            rt = [R_var[g][j] for j in range(1 + n_vars) if vals[j]]
            for h in range(g):
                lt.append(add_and(L_var[g][1 + n_vars + h], gvars[h]))
                rt.append(add_and(R_var[g][1 + n_vars + h], gvars[h]))
            gvars.append(add_and(add_xor_list(lt), add_xor_list(rt)))
        for oi in range(n_out):
            ot = [O_var[oi][j] for j in range(1 + n_vars) if vals[j]]
            for h in range(K):
                ot.append(add_and(O_var[oi][1 + n_vars + h], gvars[h]))
            ov = add_xor_list(ot)
            clauses.append([ov] if care_list[oi][xv] else [-ov])

    with Solver(name='cadical153', bootstrap_with=clauses) as s:
        s.conf_budget(max_conflicts)
        res = s.solve_limited()
        if res is None: return "TIMEOUT"
        if not res: return "UNSAT"
        model = set(s.get_model())
        gates = [([j for j in range(1 + n_vars + g) if L_var[g][j] in model],
                  [j for j in range(1 + n_vars + g) if R_var[g][j] in model]) for g in range(K)]
        outs = [[j for j in range(1 + n_vars + K) if O_var[oi][j] in model] for oi in range(n_out)]
        return ("SAT", gates, outs)

print("\nSAT synthesis for h2 alone:")
for K in (1, 2, 3):
    t0 = time.time()
    r = synth_multi(6, [care_h2], K, max_conflicts=100000)
    print(f"  h2 K={K}: {r if not isinstance(r, tuple) else ('SAT', r[1], r[2])} ({time.time()-t0:.2f}s)", flush=True)
    if isinstance(r, tuple): break

print("\nSAT synthesis for (h0, h1, h2) jointly:")
for K in (3, 4, 5, 6):
    t0 = time.time()
    r = synth_multi(6, [care_h0, care_h1, care_h2], K, max_conflicts=150000)
    print(f"  (h0,h1,h2) K={K}: {r if not isinstance(r, tuple) else ('SAT', r[1], r[2])} ({time.time()-t0:.2f}s)", flush=True)
    if isinstance(r, tuple): break

# === CHECK RECOVER6: How many folded bits determine carry[1] at A = 6?! ===
print("\n=== CHECK RECOVER6 (carry[1] at A = 6) ===", flush=True)
T_aft6 = (u >> 7) & 0x1FFF  # 13 bits: bit 0 = P_after[6], bits 1..12 = T_aft7[0..11]!
s_aft = (T_aft6 >> 12) & 1
L5 = (u >> 6) & 1  # top bit of L = P_after[5]!
for nb in (4, 5, 6):
    # fold top nb bits of T_aft6 (bits 11, 10, ..., 12-nb) + L5 + c0
    key = c0 | (L5 << 1)
    for j in range(nb):
        bit = ((T_aft6 >> (11 - j)) & 1) ^ s_aft
        key = key | (bit << (2 + j))
    mp = {}
    col = 0
    for k, v in zip(key, c1):
        k = int(k); v = int(v)
        if k in mp and mp[k] != v: col += 1
        mp[k] = v
    print(f"  RECOVER6 with {nb} folded bits + L5 + c0: collisions={col}, care_size={len(mp)}/{1<<(nb+2)}", flush=True)

# === ALSO CHECK A = 5 (L = P[:5], 5 low bits!) ===
print("\n=== CHECK A = 5 SPLIT ===", flush=True)
delta5 = (u >> 6) - (P >> 5)
print(f"  delta5 = (P[:5] + (C>>1)) >> 5: min={delta5.min()}, max={delta5.max()}")
for nb in (4, 5, 6):
    key_b = (delta5 & 3)
    for j in range(nb):
        bit_b = ((T_bef7 >> (10 - j)) & 1) ^ s_bef
        key_b = key_b | (bit_b << (2 + j))
    mp = {}
    col = 0
    for k, d in zip(key_b, delta5):
        k = int(k); d = int(d)
        if k in mp and mp[k] != d: col += 1
        mp[k] = d
    print(f"  A=5 with 2 carry bits + {nb} folded bits: col_before={col}, keys={len(mp)}", flush=True)
