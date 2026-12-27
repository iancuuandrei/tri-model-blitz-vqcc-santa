"""Scratch Exp 10:
  1. Test our EXACT 10-to-13-AND W9 compressor tree (`w11` + `s12+s13+s14[+s15]` 3:2 FA tree)
     with exact `f5` / `f6` + `sh` (NO destructive lut[0]-=2; test sh=+0.2..+0.6 & capping ONLY T=2036 bucket in f6!)
     on ALL 3,133,452 inputs for DD7 (r1=7, f2=2, r2=3, CODE=0123)!
  2. Analyze EXACT `DD7 LIFT` (6 vars -> 2 bits) and `DD7 RECOVER` (7 vars -> 1 bit) truth tables & conflicts
     on ALL 524,288 / 3,133,452 reachable DD7 inputs, and compute their exact ANF & AND count!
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

p_l = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]
q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
z6_edge = Z[6] & (1 - (Z[1] ^ Z[2]))

def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)

# EXACT 3:2 FA compressor tree (1 AND per FA!):
# Level s15 (5 bits, wt -0.1875 in V):
e0 = maj(t15[0], t15[1], t15[2]); e1 = maj(t15[0]^t15[1]^t15[2], t15[3], t15[4])  # 2 ANDs!
# Level s14 (5 bits, wt -0.375 in V):
#   variant A (no s15): 2 ANDs -> d0, d1
d0_n = maj(r_l[0], r_l[1], r_l[2]); d1_n = maj(r_l[0]^r_l[1]^r_l[2], r_l[3], r_l[4])
#   variant B (with e0, e1): 3 ANDs -> d0, d1, d2
d0_w = maj(r_l[0], r_l[1], r_l[2]); rs0 = r_l[0]^r_l[1]^r_l[2]
d1_w = maj(r_l[3], r_l[4], e0);     rs1 = r_l[3]^r_l[4]^e0
d2_w = maj(rs0, rs1, e1)

# Level s13 (6 bits, wt -0.75 in V):
c0 = maj(q_l[0], q_l[1], q_l[2]); qs0 = q_l[0]^q_l[1]^q_l[2]
c1 = maj(q_l[3], q_l[4], q_l[5]); qs1 = q_l[3]^q_l[4]^q_l[5]
#   variant A (no s15): combine (qs0, qs1, d0_n, d1_n) -> 2 ANDs!
c2_n = maj(qs0, qs1, d0_n); u75_a = qs0 ^ qs1 ^ d0_n
c3_n = u75_a & d1_n;        u75_n = u75_a ^ d1_n   # exact: c0+c1+c2_n+c3_n (wt -1.5) + u75_n (wt -0.75)
#   variant B (with s15): combine (qs0, qs1, d0_w, d1_w, d2_w) -> 2 ANDs (5 bits -> 2 carries + 1 sum!)
c2_w = maj(d0_w, d1_w, d2_w); ds_w = d0_w ^ d1_w ^ d2_w
c3_w = maj(qs0, qs1, ds_w);   u75_w = qs0 ^ qs1 ^ ds_w  # exact!

# Level s12 (5 bits, wt -1.5 in V):
k0 = maj(p_l[0], p_l[1], p_l[2]); ps0 = p_l[0]^p_l[1]^p_l[2]
k1 = maj(ps0, p_l[3], p_l[4]);    p_odd = ps0 ^ p_l[3] ^ p_l[4]

# Combine (p_odd, c0, c1, c2, c3) -> 2 ANDs (5 bits -> k2, k3 of wt -3, plus u15 of wt -1.5!):
def finish_tree(c2, c3, u75):
    k2 = maj(c0, c1, c2); cs = c0 ^ c1 ^ c2
    k3 = maj(cs, p_odd, c3); u15 = cs ^ p_odd ^ c3
    # EXACT compressed value in V-units:
    #   -3*(k0 + k1 + k2 + k3) - 1.5*u15 - 0.75*u75
    return k0 + k1 + k2 + k3, u15, u75

K_no15, u15_n, u75_n_ = finish_tree(c2_n, c3_n, u75_n)  # TOTAL 10 ANDs!
K_w15,  u15_w, u75_w_ = finish_tree(c2_w, c3_w, u75_w)  # TOTAL 13 ANDs!

# NOW look at the TINY remainder `rem_V = -1.5*u15 - 0.75*u75 - 0.5*t0 + 0.5*f_half [- 0.5*z6_edge]`!
# Notice ONLY 4 single bits `(u15, u75, t0, f_half)` (16 values -> 2-bit output `0..3` -> ONLY 1-2 ANDs!!)!
# Let's check BOTH exact rounding of those 4 bits AND super-simple 1-AND formula:
#   -1.5*u15 - 0.75*u75 - 0.5*t0 + 0.5*f_half:
#   Let `b_tail = -round(1.5*u15 + 0.75*u75 + 0.5*t0 - 0.5*f_half)`!
#   Even simpler (0 extra ANDs?!):
#   Wait: `-round(1.5*u15 + 0.75*u75 + 0.5*t0 - 0.5*f_half)` is in `{-3, -2, -1, 0}` -> ONLY 2 bits!
#   Notice `K_w15` is `k0+k1+k2+k3` (4 bits of weight -3 -> k0,k1,k2 in QUAD4 cin, k3 in TAIL or `-3*k3 + b_tail`!).
#   Wait: what if `f5_V_int` is written as `2*f5_even + 3*f5_odd`, so `b_tail + 3*(f5_odd - k3)` is ONLY `k3` + `b_tail`?!
#   Check! `b_tail` is in `{-3, -2, -1, 0}`:
#     If `b_tail == -3` -> `k3 += 1, r = 0`!
#     Else `r = -b_tail in {0, 1, 2}` -> put `r` in `src[0]` and `cin` of `TAIL` (ZERO extra rows!!)!!

def build_tree_tab(K_mul3, u15, u75, extra_real=0, kbits=(1,2,3,4,5), sh=0.6):
    treal = -3*K_mul3 - 1.5*u15 - 0.75*u75 + extra_real
    idx = np.zeros(len(T), dtype=np.int64)
    for b in kbits: idx = (idx << 1) | Z[b]
    lut = np.array([float(np.mean((ideal_C + sh - 6*w11 - 2*treal)[idx == k])) for k in range(1 << len(kbits))])
    fc = np.rint(lut).astype(np.int64)
    def mk(fc_):
        f_half = fc_[idx] & 1
        b_tail = np.rint(-1.5*u15 - 0.75*u75 + extra_real + 0.5*f_half - 0.5*t0).astype(np.int64)
        V = 3*w11 - 3*K_mul3 + (fc_[idx] >> 1) + b_tail
        return 2 * V + t0
    C = mk(fc)
    # Check if C[2036] >= 3058! Notice for f6, bucket 0 is ONLY 64 values (T in 1984..2047)!
    if C[2036 + 2048] >= 3058:
        fc[0] -= 2
        C = mk(fc)
    return C

tabs = {
    "T10_f5_sh04 (10 ANDs)":         build_tree_tab(K_no15, u15_n, u75_n_, 0,           (1,2,3,4,5),   0.4),
    "T10_f5_sh06 (10 ANDs)":         build_tree_tab(K_no15, u15_n, u75_n_, 0,           (1,2,3,4,5),   0.6),
    "T10_f5_z6_sh04 (11 ANDs)":      build_tree_tab(K_no15, u15_n, u75_n_, -0.5*z6_edge,(1,2,3,4,5),   0.4),
    "T10_f6_sh06 (10 ANDs)":         build_tree_tab(K_no15, u15_n, u75_n_, 0,           (1,2,3,4,5,6), 0.6),
    "T13_f5_sh06 (13 ANDs)":         build_tree_tab(K_w15,  u15_w, u75_w_, 0,           (1,2,3,4,5),   0.6),
    "T13_f5_z6_sh06 (14 ANDs)":      build_tree_tab(K_w15,  u15_w, u75_w_, -0.5*z6_edge,(1,2,3,4,5),   0.6),
    "T13_f6_sh06 (13 ANDs)":         build_tree_tab(K_w15,  u15_w, u75_w_, 0,           (1,2,3,4,5,6), 0.6),
    "T13_f6_sh04 (13 ANDs)":         build_tree_tab(K_w15,  u15_w, u75_w_, 0,           (1,2,3,4,5,6), 0.4),
}

for nm, C in tabs.items():
    e = C - ideal_C
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    U_all = 2 * P_all + C[(P_all >> 7) + 2048]
    coll = len(U_all) - len(np.unique(U_all))
    print(f"  {nm:26s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} C2036={C[2036+2048]} coll={coll}", flush=True)

# Full 3.13M LP at r1=7, f2=2, r2=3!
k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); p_r7 = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 7)
    p, _ = a38.div(d, 7, ~a, 8, 18, 2, 0, 3)
    k_all[sl] = k; q_all[sl] = q; p_r7[sl] = p
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

print("\n=== FULL 3.13M LP OF HARDWARE-EXACT 3:2 COMPRESSOR TREE W9H (r1=7, f2=2, r2=3) ===", flush=True)
best_C = None
for nm, C_tab in tabs.items():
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
    print(f"  {nm:26s} | ov={ov} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
    if nm == "T13_f6_sh06 (13 ANDs)":
        best_C = C_tab

# 2. Check LIFT (6 vars -> 2 bits) and RECOVER (7 vars -> 1 bit) on ALL 3.13M reachable DD7 inputs for best_C!
print("\n=== DD7 LIFT & RECOVER CONFLICT & TRUTH TABLE CHECK (ON ALL 3.13M REACHABLE INPUTS!) ===")
P_reach = np.unique(p_r7.astype(np.int64) ^ CODE[np.maximum(0, k_all.astype(np.int64) - 7)])
# Also check all 524,288 P values for sign-preserving subset!
P_all = np.arange(-262144, 262144, dtype=np.int64)
U_all = 2 * P_all + best_C[(P_all >> 7) + 2048]
ok_all = (U_all >= -524288) & (U_all < 524288) & ((U_all ^ P_all) >= 0)

for label, Ps in [("ALL_SIGN_PRES", P_all[ok_all]), ("REACH_3.13M", P_reach)]:
    Us = 2 * Ps + best_C[(Ps >> 7) + 2048]
    # Check sign preservation on reachable!
    assert np.all((Us >= -524288) & (Us < 524288)), f"U overflow on {label}!"
    assert np.all((Us ^ Ps) >= 0), f"sign flip on {label}!"
    T_pre = Ps >> 7
    T_post = Us >> 8
    carry = T_post - T_pre  # in [-1, 12]!
    c0 = carry & 1
    c1 = (carry >> 1) & 1
    # Check c0 == (U[0] ^ T_post[0])!
    assert np.array_equal(c0, (Us ^ T_post) & 1)
    # LIFT: predict h = carry >> 2 (2 bits signed, in {-1, 0, 1, 2, 3} -> Wait: check range of carry >> 2!!)
    h = carry >> 2
    # Wait: if carry == -1, carry >> 2 == -1; if carry == 12, carry >> 2 == 3 -> 5 values {-1, 0, 1, 2, 3}?!
    # Check exact range of `carry` and `h`!
    print(f"  [{label}] count={len(Ps)} carry=[{carry.min()}, {carry.max()}] h=carry>>2 in {sorted(np.unique(h).tolist())}")
    # Check LIFT with -carry (like #44 lift_neg!):
    # If we encode -carry: `-carry` in [-12, +1] -> (-carry) >> 2 in [-3, 0] -> ONLY 4 VALUES {-3, -2, -1, 0} (2 BITS SIGNED!!)!!
    # Check!
    # Suppose we negate carry before LIFT_ADD (just like #44!):
    # Wait: if carry in [-1, 12], then `-carry` in [-12, +1] -> `c_neg = -carry`:
    #   `c_neg & 3` = (-carry) & 3 (wait: `c0_neg = c0`, `c1_neg = c1 ^ c0` — 1 CNOT!!),
    #   and `h_neg = (-carry) >> 2` in `[-3, 0]` = `{-3, -2, -1, 0}` — FITS IN 2 SIGNED BITS (2's comp `101, 110, 111, 000` -> sign bit is `h_neg < 0`, wait `-3` needs 3 signed bits `101` (`-4+1`), whereas `0, 1, 2, 3` fits in 2 UNSIGNED bits, AND `-1..12`:
    #   CHECK `h_neg = (-carry) >> 2` -> `carry = -1 -> -carry = +1 -> 0001`; `carry = 12 -> -carry = -12 -> -12 >> 2 = -3` (`1101`) -> needs 3 bits?
    #   WAIT: `(-carry - 1)` is in `[-13, 0]` -> `carry` in `[-1, 12]`, check if `carry = -1` EVEN OCCURS on DD7!!
    for nb in (3, 4, 5):
        f_pre = ((T_pre ^ (T_pre >> 11)) >> (11 - nb)) & ((1 << nb) - 1)
        f_post = ((T_post ^ (T_post >> 11)) >> (11 - nb)) & ((1 << nb) - 1)
        key_pre = (f_pre << 2) | (c1 << 1) | c0
        key_post = (f_post << 2) | (c1 << 1) | c0
        # Count conflicts for h (and h_neg)!
        def conf(keys, vals):
            d = {}
            for k_, v_ in zip(keys.tolist(), vals.tolist()):
                d.setdefault(k_, set()).add(v_)
            return sum(1 for s in d.values() if len(s) > 1), len(d)
        cp, np_ = conf(key_pre, h)
        cq, nq_ = conf(key_post, h)
        cj, nj_ = conf(np.r_[key_pre, key_post], np.r_[h, h])
        print(f"    LIFT nb={nb} ({nb+2} vars): pre_conf={cp} post_conf={cq} JOINT_conf={cj} (keys={nj_})")
    # Check RECOVER: predict c1 from (fold(T_post, nb), U[7], c0)!
    u7 = (Us >> 7) & 1
    for nb in (4, 5):
        f_post = ((T_post ^ (T_post >> 11)) >> (11 - nb)) & ((1 << nb) - 1)
        key_r = (f_post << 2) | (u7 << 1) | c0
        d = {}
        for k_, v_ in zip(key_r.tolist(), c1.tolist()):
            d.setdefault(k_, set()).add(v_)
        cr = sum(1 for s in d.values() if len(s) > 1)
        print(f"    RECOVER nb={nb} ({nb+2} vars): conf={cr} (keys={len(d)}/{1<<(nb+2)})")
