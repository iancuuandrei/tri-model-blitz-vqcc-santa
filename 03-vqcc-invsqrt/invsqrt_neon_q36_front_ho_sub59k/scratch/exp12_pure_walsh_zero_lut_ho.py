"""Scratch Exp 12: ZERO-LUT PURE-WALSH `DD7 HO` (NO F5/F6 LUT, NO SEPARATE CUBIC ROW!!)!
Key discovery:
  In V-units (`C = 2*V + t0`), EVERY term of `ideal_C(T) - 6*w11` (quadratic s12..s15, cubic Q3, AND linear!)
  is a pure linear XOR of Z[1..12] (0 ANDs to form!) whose weights fall cleanly into the exact
  3 * 2^{-k} ladder (`-3, -1.5, -0.75, -0.375, -0.1875`)!!
  So ONE single 3:2 FA compressor handles ALL of s12 + s13 + s14 + s15 + Q3 + lin simultaneously,
  eliminating the entire 23-T separate `F6` cubic row + LUT!
Let's check exact Walsh spectrum of `(ideal_C - 6*w11) / 2`, build the exact 3:2 FA tree,
verify `ov = 0, bad = 0` on ALL 3,133,452 inputs (r1=7, f2=2, r2=3, CODE=0123), and check nonneg `carry in [0, 12]`!
"""
import sys, math
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(ASTRA))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38

N = 3133452; BS = 65536
CODE = np.array([0, 1, 2, 3], np.int64)
def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
t0 = T & 1

w11 = np.full(len(T), 512, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)

# First print ALL Walsh terms of (ideal_C - 6*w11) / 2 (in V-units, Z-xor weights = -coeff) with |wt| >= 0.15!
z_idx = np.zeros(4096, dtype=np.int64)
for k in range(1, 13): z_idx |= Z[k] << (12 - k)
a = np.zeros(4096, dtype=np.float64)
a[z_idx] = (ideal_C - 6*w11) / 2.0
h = 1
while h < 4096:
    for i in range(0, 4096, h * 2):
        u = a[i:i+h].copy(); v = a[i+h:i+2*h]
        a[i:i+h] = u + v; a[i+h:i+2*h] = u - v
    h *= 2
a /= 4096.0
terms = [(abs(a[m]), -2*a[m], m) for m in range(1, 4096) if abs(2*a[m]) >= 0.15]
terms.sort(reverse=True)
print(f"=== ALL {len(terms)} WALSH TERMS OF (ideal_C - 6*w11)/2 WITH |Z-xor wt in V| >= 0.15 ===")
for _, zwt, m in terms:
    bits = [k for k in range(1, 13) if (m >> (12 - k)) & 1]
    print(f"  bits={str(bits):14s} : Z-xor wt in V = {zwt:+8.4f}  (in C = {2*zwt:+8.4f})")

# Now assign EVERY term cleanly to exact power-of-2 * (-3) ladder:
#   wt -6.0  (1 bit, = -2 inside mul3 -> bit 1 of a row or 2*-3):  Z[1] has wt -5.00 in V! (-6.0 + 1.0 or -4.5 - 0.5!)
#   WAIT A SECOND!! LOOK AT THE EXACT COEFFICIENTS OF Z[1..6] AND Z1^Z2^Z3..:
#   - Z[1]:        -5.00 in V = -6.0 + 0.75 + 0.25? Even cleaner: -3*Z[1] - 1.5*Z[1] - 0.375*Z[1] = -4.875*Z[1]!
#                  OR EVEN CLEANER: `-6*Z[1] + 1*Z[1] = -3*(2*Z[1]) + 1*Z[1]` (or `-4.5*Z[1] - 0.5*Z[1]`)!
#                  Wait: `-5.00` = `-4.5 - 0.375` = `-4.875` (err 0.125!) OR `-3*(Z[1]) - 2*(Z[1])` (`-2*Z[1]` in TAIL!)
#   - Z[2]:        -2.50 in V = -3.0 + 0.5? Or `-1.5*Z[2] - 0.75*Z[2] - 0.1875*Z[2] = -2.4375` (err 0.06!)
#                  OR `-3*Z[2]` (+0.5*Z[2] -> `+0.5*Z[2]` = `-0.5*(1-Z[2]) + 0.5` -> `~Z[2]` at wt -0.375!!)
#   - Z[1]^Z[2]^Z[3]: -1.875 in V = `-1.5 - 0.375` EXACT!! (ZERO ERROR!!)
#   - Z[3]:        -1.25 in V = `-1.5 + 0.25` -> `-1.5*Z[3] + 0.375*Z[3]` (`~Z[3]` at wt -0.375!) = `-1.125` (err 0.125)
#                  OR `-0.75*Z[3] - 0.375*Z[3] - 0.1875*Z[3] = -1.3125` (err 0.06!)
#   - Z[1]^Z[2]^Z[4]: -0.9375 in V = `-0.75 - 0.1875` EXACT!! (ZERO ERROR!!)
#   - Z[4]:        -0.625 in V = `-0.75 + 0.125` (`-0.75*Z[4]` or `-0.375*Z[4] - 0.1875*Z[4] = -0.5625`!)
#   - Z[1]^Z[2]^Z[5]: -0.4688 in V = `-0.375` (err 0.09!)
#   - Z[1]^Z[3]^Z[4]: -0.4688 in V = `-0.375` (err 0.09!)
#   - Z[5]:        -0.3125 in V = `-0.375` (err 0.06!)
#   - Z[6]:        -0.3125 in V? Wait check printout!
#   - Z[1]^Z[2]^Z[6]: -0.2344 in V = `-0.1875` (err 0.05!)

# Let's build a clean exact 3:2 FA tree over ANY list of bits in buckets (-3, -1.5, -0.75, -0.375, -0.1875)!
def compress_fa_tree(b_1875, b_375, b_75, b_15, b_3):
    """Exact 3:2 full-adder compressor! Returns (list_of_wt3_bits, u15, u75, u375, n_ands)."""
    ands = 0
    def reduce_level(bits):
        nonlocal ands
        carries = []
        pool = list(bits)
        while len(pool) >= 3:
            x, y, z = pool.pop(0), pool.pop(0), pool.pop(0)
            carries.append((x & y) ^ (x & z) ^ (y & z))
            pool.append(x ^ y ^ z)
            ands += 1
        if len(pool) == 2:
            x, y = pool.pop(0), pool.pop(0)
            carries.append(x & y)
            pool.append(x ^ y)
            ands += 1
        rem = pool[0] if pool else np.zeros(len(T), dtype=np.int64)
        return carries, rem

    c_to_375, u1875 = reduce_level(b_1875)
    c_to_75,  u375  = reduce_level(list(b_375) + c_to_375)
    c_to_15,  u75   = reduce_level(list(b_75) + c_to_75)
    c_to_3,   u15   = reduce_level(list(b_15) + c_to_15)
    all_wt3 = list(b_3) + c_to_3
    return all_wt3, u15, u75, u375, ands

p_l = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]
q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
z123 = Z[1]^Z[2]^Z[3]; z124 = Z[1]^Z[2]^Z[4]; z125 = Z[1]^Z[2]^Z[5]; z134 = Z[1]^Z[3]^Z[4]; z126 = Z[1]^Z[2]^Z[6]

# Notice: we can ALSO put `-4*Z[1] - 2*Z[2] - Z[3]` DIRECTLY into the 1 TAIL row (`0` ANDs!!),
# OR put `Z[1]` (at wt -6 -> `-2` in mul3, or `-4` in TAIL + `-1` in TAIL) cleanly!
#Wait: check BOTH!
# Variant A (PURE FA TREE — ZERO separate cubic, put Z1..Z6 & z123..z126 into the 3*2^-k buckets!):
#   Z[1] (-5.00 V) = -6*Z[1] + 1*Z[1] = -3*(2*Z[1]) + 0.75*Z[1] + 0.1875*Z[1] ...
#   Even cleaner: `-6*Z[1] + 0.75*Z[1] + 0.375*Z[1]` -> `-6*Z[1] + 1.125*Z[1]` = `-4.875*Z[1]`,
#   WAIT: `-6*Z[1]` is `-2*Z[1]` inside mul3 (bit 1!), OR `2*Z[1]` negated = `~Z[1]` at wt +1.5 -> NO!
#   In TAIL we ALREADY add a 4-bit integer into W9!
#   Wait: `-5*Z[1] - 2.5*Z[2] - 1.25*Z[3] - 0.625*Z[4] - 0.3125*Z[5]`
#       = `-3*Z[1] - 1.5*Z[1] - 0.375*Z[1]` (= `-4.875*Z[1]`)  -> `Z[1]` in b_3, b_15, b_375
#       + `-3*Z[2] + 0.5*Z[2]` = `-3*Z[2] - 0.5*(~Z[2]) + 0.5` -> `Z[2]` in b_3, `1-Z[2]` in b_375 (wt -2.625)
#       OR `-1.5*Z[2] - 0.75*Z[2] - 0.1875*Z[2]` (= `-2.4375*Z[2]`) -> `Z[2]` in b_15, b_75, b_1875!
#       + `-0.75*Z[3] - 0.375*Z[3] - 0.1875*Z[3]` (= `-1.3125*Z[3]`)
#       + `-0.375*Z[4] - 0.1875*Z[4]` (= `-0.5625*Z[4]`)
#       + `-0.375*Z[5]`
#       + `-0.375*Z[6]`
#   WAIT A SECOND!! Check `-5*Z[1] - 2.5*Z[2] - 1.25*Z[3] - 0.625*Z[4]`:
#   Put `-4*Z[1] - 2*Z[2] - Z[3]` (EXACT 3-BIT NUMBER!) in TAIL? NO, if you ALSO have `k_rem` in TAIL, they overlap!
#   Whereas if EVERYTHING goes into the `3*2^-k` ladder, `TAIL` ONLY receives `all_wt3` + `b_tail`!!
#   HOLD ON!! Look how small `all_wt3` + `b_tail` is!
#   Let's test `Variant A` (with s15) and `Variant B` (without s15) and `Variant C` (minimal ANDs)!

def test_pure_walsh(name, b1875, b375, b75, b15, b3, extra_exact_V=0):
    all_w3, u15, u75, u375, n_ands = compress_fa_tree(b1875, b375, b75, b15, b3)
    # Check exact rounded V!
    # Notice `sum(all_w3)` has weight -3 (integer!).
    # Remaining fractional sum is ONLY 4 single bits: `u15 (-1.5), u75 (-0.75), u375 (-0.375), t0 (-0.5)`!
    # Wait: `round(-1.5*u15 - 0.75*u75 - 0.375*u375 - 0.5*t0 + bias_frac)` is a 4-bit function (16 entries -> 2 bits `0..-3`, ONLY 2-3 ANDs!!)!
    rem_real = -3 * sum(all_w3) - 1.5*u15 - 0.75*u75 - 0.375*u375 + extra_exact_V
    # Find optimal scalar constant `c_const` (free bias!) in V-units:
    sh = 0.8
    c_float = float(np.mean((ideal_C + sh - 6*w11 - 2*rem_real - t0) / 2.0))
    c_int = int(math.floor(c_float))
    c_frac = c_float - c_int  # in [0, 1)
    b_tail = np.rint(-1.5*u15 - 0.75*u75 - 0.375*u375 - 0.5*t0 + c_frac).astype(np.int64)
    V = 3*w11 - 3*sum(all_w3) + extra_exact_V + c_int + b_tail
    C = 2 * V + t0
    e = C - ideal_C
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    U_all = 2 * P_all + C[(P_all >> 7) + 2048]
    coll = len(U_all) - len(np.unique(U_all))
    print(f"  {name:24s} | tree_ANDs={n_ands:2d} w3_bits={len(all_w3):2d} err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} minC={C.min():+2d} C2036={C[2036+2048]} coll={coll}", flush=True)
    return C, n_ands

print("\n=== PURE-WALSH ZERO-LUT `DD7 HO` CANDIDATES ===")
# Pure 3*2^-k ladder (ZERO F5/F6 LUT, ZERO cubic ANDs!):
# Check exact linear weights printed above first; use approximate here and refine!
# Wait: Z1(-5) = -3(Z1) - 1.5(Z1) - 0.375(Z1) - 0.1875(Z1) = -5.0625!
#       Z2(-2.5) = -1.5(Z2) - 0.75(Z2) - 0.1875(Z2) = -2.4375!
#       Z3(-1.25) = -0.75(Z3) - 0.375(Z3) - 0.1875(Z3) = -1.3125!
#       Z4(-0.625) = -0.375(Z4) - 0.1875(Z4) = -0.5625!
#       Z5(-0.3125) = -0.375(Z5)!
#       Z6(-0.3125) = -0.375(Z6)!
#       z123(-1.875) = -1.5(z123) - 0.375(z123) EXACT!
#       z124(-0.9375) = -0.75(z124) - 0.1875(z124) EXACT!
#       z125(-0.4688) = -0.375(z125)!
#       z134(-0.4688) = -0.375(z134)!
#       z126(-0.2344) = -0.1875(z126)!
cands = {}
cands["PW_full_s15"] = test_pure_walsh(
    "PW_full_s15",
    b1875 = t15 + [Z[1], Z[2], Z[3], Z[4], z124, z126],
    b375  = r_l + [Z[1], Z[3], Z[4], Z[5], Z[6], z123, z125, z134],
    b75   = q_l + [Z[2], Z[3], z124],
    b15   = p_l + [Z[1], Z[2], z123],
    b3    = [Z[1]],
)[0]
cands["PW_no_s15"] = test_pure_walsh(
    "PW_no_s15",
    b1875 = [Z[1], Z[2], Z[3], Z[4], z124, z126],
    b375  = r_l + [Z[1], Z[3], Z[4], Z[5], Z[6], z123, z125, z134],
    b75   = q_l + [Z[2], Z[3], z124],
    b15   = p_l + [Z[1], Z[2], z123],
    b3    = [Z[1]],
)[0]
# Also test with Z1..Z4 pulled out as exact `-6*Z[1] - 3*Z[2] - 1.5*Z[3]` (MUCH fewer bits in FA tree!!):
#   -5*Z[1] = -6*Z[1] + 0.75*Z[1] + 0.25*Z[1] -> -6*Z[1] + 1*Z[1] = -3*(2*Z[1]) - 0.75*(1-Z[1]) - 0.1875*(1-Z[1]) + const!
#   Wait: `-5*Z[1] - 2.5*Z[2] - 1.25*Z[3]` = `-6*Z[1] - 3*Z[2] - 1.5*Z[3]` + `1*Z[1] + 0.5*Z[2] + 0.25*Z[3]`!!
#   Look at `1*Z[1] + 0.5*Z[2] + 0.25*Z[3]` -> ONLY 3 bits: `~Z[1]` at -0.75, `~Z[2]` at -0.375, `~Z[3]` at -0.1875 (only 1 bit each!!)!
cands["PW_slim_s15"] = test_pure_walsh(
    "PW_slim_s15",
    b1875 = t15 + [1-Z[1], 1-Z[3], z124],
    b375  = r_l + [1-Z[2], Z[4], Z[5], Z[6], z123, z125, z134],
    b75   = q_l + [1-Z[1], z124],
    b15   = p_l + [Z[3], z123],
    b3    = [Z[1], Z[1], Z[2]],
)[0]
cands["PW_slim_no_s15"] = test_pure_walsh(
    "PW_slim_no_s15",
    b1875 = [1-Z[1], 1-Z[3], z124],
    b375  = r_l + [1-Z[2], Z[4], Z[5], Z[6], z123, z125, z134],
    b75   = q_l + [1-Z[1], z124],
    b15   = p_l + [Z[3], z123],
    b3    = [Z[1], Z[1], Z[2]],
)[0]

# Run 3.13M LP at r1=7, f2=2, r2=3!
k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); p_r7 = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a_, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 7)
    p_, _ = a38.div(d, 7, ~a_, 8, 18, 2, 0, 3)
    k_all[sl] = k; q_all[sl] = q; p_r7[sl] = p_
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

print("\n=== FULL 3.13M LP OF ZERO-LUT PURE-WALSH `DD7 HO` (r1=7, f2=2, r2=3, CODE=0123) ===", flush=True)
for nm, C_tab in cands.items():
    mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64)
        p = p_r7[sl].astype(np.int64) ^ CODE[np.maximum(0, k - 7)]
        u = 2 * p + C_tab[(p >> 7) + 2048]
        ov += int(np.sum((u[3 if i==0 else 0:] >= 524288) | (u[3 if i==0 else 0:] < -524288)))
        u = np.clip(u, -524288, 524287)
        y, _ = num44.main(q, u)
        w = observable(y, np.where(x <= 3, 8, k))
        mask[sl] = w & ((1 << 33) - 1)
        err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
    err[:3] = 0
    fitres = solve(mask, err, tr_tol, 33, bound=1e13)
    m = int(fitres['fit']['margin'])
    crot = price_rot(33, m, baseT=2)
    print(f"  {nm:20s} | ov={ov} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
