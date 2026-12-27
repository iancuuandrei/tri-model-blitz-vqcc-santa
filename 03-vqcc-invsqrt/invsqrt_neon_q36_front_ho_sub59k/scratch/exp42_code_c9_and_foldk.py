"""Test TWO immediate FOLD_K cuts:
1. CODE = (0, 1, c9) for c9 in 3..63 on x = 4..15 (k = 9) — can we ELIMINATE special_x4 (-2.00 T!)?!
   Also check CODE = (0, c8, c9) for c8 in 1..15, c9 in 1..63!
2. Proper `class_opt.one_product` search for PRE_FI giving a 2-T Half 0 (-1.00 T!) + 4-T Half 1!
"""
import sys, random
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from numeric import M, main, reference
from folded import correction
from router import observable
from angles import fit as rational_angles
from norm_root import SMALL_N
from rare import cols
from prefix import compact, solve

# === PART 1: TEST CODE = (0, c8, c9) WITHOUT special_x4! ===
print("=== PART 1: TEST CODE = (0, c8, c9) WITHOUT special_x4 (-2.00 T in FOLD_K!) ===", flush=True)
h_cor = correction()
ang = rational_angles()
delta_ang = np.array(ang['delta'], dtype=np.int64)

# Compute exact (q, D_raw) for x = 1..255 (with SMALL_N for x=1,2,3 -> k=8)
x255 = np.arange(1, 256, dtype=np.int64)
k_raw, _, q_raw, dr_raw = M.norm_root(x255)
q_in = q_raw.copy(); dr_in = dr_raw.copy(); k_route = k_raw.copy()
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
for j in range(1, 4):
    m = x255 == j
    k_route[m] = 8; q_in[m] = q3[j - 1]; dr_in[m] = dr3[j - 1]
s255, _ = M.div1(q_in, dr_in)
D_raw = M.div2_dividend(s255, np.zeros_like(k_route))
tar255, tol255 = reference(x255)

def check_class(k_val, c_val, mask_x):
    """Check if XORing D_raw with c_val on inputs mask_x has 0 wraps, 0 collisions with k=7, and max_ratio < 0.99!"""
    idx = np.where(mask_x)[0]
    D_mod = M._wrap(D_raw[idx] ^ c_val, 18)
    z, _ = M.div2(q_in[idx], D_mod)
    _, P = M.quotient(z)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    # Check 20-bit signed overflow / sign flip!
    if np.any((u < -524288) | (u >= 524288) | ((u ^ P) < 0)):
        return False, 999.0, "WRAP"
    y, _ = main(q_in[idx], u)
    w = observable(y, np.full(len(idx), k_val, dtype=np.int64))
    # Compute exact phase error with existing angles (and best 1/8-turn offset for x=4..15 / x=1..3)!
    ph_adj = ((w[:, None] >> np.arange(33)) & 1) @ delta_ang
    # For k=9 (x=4..15): offset is 0 (remember x=4 only had offset 1 because of special_x4! Without special_x4, offset=0? Wait: check!)
    # Actually check base phase = (w << 28) + ph_adj, and check error mod 2^61 (1/8-turn) or exact offset=0!
    base_ph = (w.astype(np.uint64) << np.uint64(28)) + ph_adj.astype(np.uint64)
    if k_val == 9:
        # Check with offset == 0 for ALL x=4..15! (Note: in NORM, k=9 gets zp(1<<62) = 2/8 turn? Wait: let's check!)
        # Wait: in exception.py, offset(4..15) is 0 except offset(4)==1!
        # Let's check exact err with offset=0!
        err = (base_ph - tar255[idx]).view(np.int64)
        ratios = np.abs(err) / tol255[idx]
        return bool(ratios.max() < 0.99), float(ratios.max()), f"x={int(x255[idx[np.argmax(ratios)]])}"
    else:
        # k=8: x=16..63 has offset=0, x=1,2,3 has offset=(7,4,3)
        offs = np.where(x255[idx] == 1, 7, np.where(x255[idx] == 2, 4, np.where(x255[idx] == 3, 3, 0))).astype(np.uint64) << np.uint64(61)
        err = (base_ph + offs - tar255[idx]).view(np.int64)
        ratios = np.abs(err) / tol255[idx]
        return bool(ratios.max() < 0.99), float(ratios.max()), f"x={int(x255[idx[np.argmax(ratios)]])}"

# Check injectivity of (q_in, D_in) across x=1..255 too!
m7 = k_route == 7; m8 = k_route == 8; m9 = k_route == 9
keys7 = set(zip(q_in[m7].tolist(), D_raw[m7].tolist()))

print("Testing c9 in 1..63 (with c8 = 1) for ZERO-special_x4 k=9:")
ok_c9 = []
for c9 in range(1, 64):
    if c9 == 1: continue
    # Check collision with k=7 and k=8 (c8=1)
    D8 = M._wrap(D_raw[m8] ^ 1, 18)
    D9 = M._wrap(D_raw[m9] ^ c9, 18)
    keys8 = set(zip(q_in[m8].tolist(), D8.tolist()))
    keys9 = set(zip(q_in[m9].tolist(), D9.tolist()))
    if (keys9 & keys7) or (keys9 & keys8):
        continue
    ok, mr, wx = check_class(9, c9, m9)
    if ok:
        ok_c9.append((mr, c9, wx))
        print(f"  *** PASS c9={c9:2d} (bin={c9:06b}, wt={c9.bit_count()}): max_ratio={mr:.6f} ({wx}) ***", flush=True)
    elif mr < 5.0:
        print(f"      near c9={c9:2d}: max_ratio={mr:.6f} ({wx})", flush=True)
print(f"Total ZERO-special_x4 c9 hits (with c8=1): {len(ok_c9)}")

# Also check if c8 in 1..7, c9 in 1..31 works!
if not ok_c9:
    print("Checking all (c8, c9) in 1..15 x 1..31:")
    for c8 in range(1, 16):
        ok8, mr8, wx8 = check_class(8, c8, m8)
        if not ok8: continue
        D8 = M._wrap(D_raw[m8] ^ c8, 18)
        keys8 = set(zip(q_in[m8].tolist(), D8.tolist()))
        if keys8 & keys7: continue
        for c9 in range(1, 32):
            if c9 == c8: continue
            D9 = M._wrap(D_raw[m9] ^ c9, 18)
            keys9 = set(zip(q_in[m9].tolist(), D9.tolist()))
            if (keys9 & keys7) or (keys9 & keys8): continue
            ok9, mr9, wx9 = check_class(9, c9, m9)
            if ok9:
                print(f"  *** PASS c8={c8} c9={c9}: mr8={mr8:.5f} mr9={mr9:.5f} ***", flush=True)
                ok_c9.append((mr9, c8, c9))
                break
        if ok_c9: break
