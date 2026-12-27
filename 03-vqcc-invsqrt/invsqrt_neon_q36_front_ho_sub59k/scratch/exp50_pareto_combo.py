"""Full 3,133,452-input LP Pareto sweep using work_cr/find_support.py's exact Chart('root') pipeline!
Tests:
  1. Standalone HO cubic / pair perturbations (dropping g_w, x, etc.)
  2. DIV2 j=18 code=5 (-3.00 T) + HO perturbations COMBO (testing shared margin floor!)
  3. DIV1 tail 0-AND carry rules (j=16, 15, 14) standalone + COMBO!
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from screen import Chart
from router import observable
from folded import correction
from exception import offset, adjust_pre_div2, target_x4
from numeric import M, main

t0 = time.time()
ch = Chart('root')
h_base = correction().copy()
x255 = np.arange(1, 256, dtype=np.int64)
k255, q255, p255_base, _, _ = adjust_pre_div2(x255)
off255 = offset(x255).astype(np.uint64) << 61

def prep_and_lp(h_use, p_override=None, p255_override=None):
    if p_override is not None:
        ch.p[:] = p_override
        ch.raw[:] = p_override[:255]
    ch.prepare(h_use, (0, 1, 3, 2), 4)
    if ch.wrap > 0:
        return None
    for i in range(0, 1048576, 65536):
        ix = slice(i, i + 65536)
        ch.w[ix] = observable(ch.w[ix] >> ch.k[ix], ch.k[ix])
    ch.error = ((ch.w.astype(np.uint64) << 28) - ch.tar).view(np.int64)
    p255 = p255_base if p255_override is None else p255_override
    u255 = 2 * p255 + h_use[(p255 >> 7) + 2048]
    if np.any((u255 >= 524288) | (u255 < -524288) | ((u255 ^ p255) < 0)):
        return None
    y255, _ = main(q255, u255)
    ch.w[:255] = observable(y255, k255)
    ch.error[:255] = ((ch.w[:255].astype(np.uint64) << 28) + off255 - ch.tar[:255]).view(np.int64)
    return ch.lp(drop=0, mask=0, stop=True)[0]

p_orig_all = ch.p.copy()
r0 = prep_and_lp(h_base)
base_c = r0['charge']
print(f"Baseline: m={r0['margin']:,}, C_rot={base_c:.6f}, worst_x={r0['worst_x']} ({time.time()-t0:.1f}s)", flush=True)

T_grid = np.arange(-2048, 2048, dtype=np.int64)
s_g = (T_grid >> 11) & 1
A_g = 1 ^ ((T_grid >> 10) & 1) ^ s_g
B_g = 1 ^ ((T_grid >> 9) & 1) ^ s_g
D_g = 1 ^ ((T_grid >> 8) & 1) ^ s_g
g_ex = A_g ^ (A_g & B_g) ^ (B_g & D_g)
x_ex = A_g & D_g
y_ex = A_g & B_g
uc_ex = g_ex + 2 * x_ex + 4 * y_ex

def test_h(label, dT_est, uc_new, p_ov=None, p255_ov=None):
    dh = (1 - 2 * s_g) * (uc_new - uc_ex)
    h_new = (h_base + dh).astype(np.int32)
    r = prep_and_lp(h_new, p_ov, p255_ov)
    if r is None:
        print(f"  {label:44s}: WRAP/SIGN FAIL", flush=True)
        return None
    if r['rejected']:
        print(f"  {label:44s}: REJECTED (bound={r.get('bound', 0):.0f})", flush=True)
        return None
    drot = r['charge'] - base_c
    print(f"  {label:44s}: m={r['margin']:10,d} x={r['worst_x']:7d} dRot={drot:+6.3f} dT={dT_est:+5.2f} NET={dT_est+drot:+6.3f}", flush=True)
    return r

print("\n=== 1. STANDALONE HO CUBIC PERTURBATIONS ===")
passing_h = [("exact", 0.0, uc_ex)]
# Test all 16 linear g approximations with <= 3/8 mismatches
for c0 in (0, 1):
    for cA in (0, 1):
        for cB in (0, 1):
            for cD in (0, 1):
                g_lin = (c0 ^ (cA * A_g) ^ (cB * B_g) ^ (cD * D_g))
                mm = int(np.sum((g_lin != g_ex)[:2048:256]))
                if mm <= 3:
                    uc = g_lin + 2 * x_ex + 4 * y_ex
                    r = test_h(f"g_lin({c0},{cA},{cB},{cD}) mm={mm}/8", -2.50, uc)
                    if r is not None:
                        passing_h.append((f"g_lin({c0},{cA},{cB},{cD})", -2.50, uc))

# Test g = A ^ (A&B) (reuses y=A&B!), and x alternatives, and combined g+x!
for name, dT_e, uc in [
    ("g=A^(A&B) [reuse y]", -2.00, (A_g ^ y_ex) + 2*x_ex + 4*y_ex),
    ("g=A^(B&D) [drop A&B]", 0.00, (A_g ^ (B_g & D_g)) + 2*x_ex + 4*y_ex),
    ("x=A&B [reuse y]", -2.50, g_ex + 2*y_ex + 4*y_ex),
    ("x=A", -2.50, g_ex + 2*A_g + 4*y_ex),
    ("x=D", -2.50, g_ex + 2*D_g + 4*y_ex),
    ("x=0", -2.50, g_ex + 4*y_ex),
    ("g=A, x=A&B [only y!]", -5.00, A_g + 2*y_ex + 4*y_ex),
    ("g=A^y, x=A&B [only y!]", -4.50, (A_g ^ y_ex) + 2*y_ex + 4*y_ex),
    ("g=A, x=A [only y!]", -5.00, A_g + 2*A_g + 4*y_ex),
    ("g=A+1, x=A&D (check +1 bias)", -2.50, (1 - A_g) + 2*x_ex + 4*y_ex),
]:
    r = test_h(name, dT_e, uc)
    if r is not None:
        passing_h.append((name, dT_e, uc))

# Also test dropping bit-0 pairs (weight 1) in col -1? Wait: exp40b already showed dropping (6,7)/(5,8)/(5,7) failed.
# What about shifting bias by +/-1 on g_lin?
for name, g_lin in [("g=A", A_g), ("g=A^y", A_g ^ y_ex)]:
    for db in (-1, +1):
        dh = (1 - 2 * s_g) * ((g_lin + 2*x_ex + 4*y_ex) - uc_ex) + db
        h_new = (h_base + dh).astype(np.int32)
        r = prep_and_lp(h_new)
        if r and not r['rejected']:
            drot = r['charge'] - base_c
            print(f"  {name} + bias {db:+d}                              : m={r['margin']:10,d} x={r['worst_x']:7d} dRot={drot:+6.3f}", flush=True)

# 2. Now compute P with DIV2 j=18 code=5 (carry = b = v[6])!
print("\n=== 2. DIV2 j=18 code=5 (-3.00 T) + HO COMBO ===")
# Compute exact P_j18c5 on all 3,133,452 inputs!
x_all = np.arange(1, len(ch.k) + 1, dtype=np.int64)
# Wait: ch.p has P for x=1..3,133,452 where DIV2 j=18 only changes bit 0 of P!
# Let's check exact DIV2 j=18 change on z -> P:
# In M.div2(q, D), j=18 is the LAST step (u[0] += (1-2*s18)*(...)), changing ONLY bit 0 of P (or +/-1 on P)!
# Let's run exact M.norm_root + M.div1 + M.div2_j18_code5 in chunks of 500k (RAM <= 200 MB!)
from norm_root import SMALL_N
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
q4, D4 = target_x4()

def run_div2_mod(q, D, mod_j18_code5=True):
    d = 2 * q + 1
    w = D.copy()
    for j in range(1, 19):
        s = (w < 0).astype(np.int64)
        # Normal M.div2 step! Check M.div2 exact formula via direct call for j=1..17?
        pass
    return w

import inspect
print(inspect.getsource(M.div2), flush=True)
print(inspect.getsource(M.quotient), flush=True)
