"""Scratch Exp 13: W10 (3*w12, ZERO-AND s12!) vs W9 (3*w11) Exact DD7 HO Comparison!
Tests BOTH:
  (A) Exact Tape(36) adder + mul3 costs for W9 (9 bits, C=5) vs W10 (10 bits, C=4/5, overflow on i=2/TAIL!)
      with fixed pebble11 enabled!
  (B) Full 3.13M LP margin & C_rot for hardware-exact, ZERO-F6-LUT circuits:
      - W10: 3*w12 (0 ANDs!) + {none, s13 (3 ANDs), s13+s14 (6 ANDs), s13+s14+s15 (8 ANDs)}
             + 3-bit / 4-bit odd cubic (2-4 ANDs!) — with U[0] = T[0] (slot erased for 0 T!)
      - W9:  3*w11 (0 ANDs!) + T10/T13 + 4-bit odd cubic (3-4 ANDs!)
      - Pure-Walsh W9 & W10 with FIXED linear weights from task-381!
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
import core, pebble11
from core import Tape, ONE, plus, NW, K

# Enable fixed pebble11!
_orig_plan = NW.plan
def _better_plan(L, C):
    mv0, c0 = _orig_plan(L, C)
    if L >= 1:
        mv1, _ = pebble11.path(L, C)
        got = NW.run_moves(L, C, list(mv1))
        if got is not None and got < c0 - 1e-12:
            return list(mv1), got
    return mv0, c0
NW.plan = _better_plan

# ==============================================================================
# PART 1: EXACT Tape(36) ADDER + MUL3 COSTS FOR W9 vs W10!
# ==============================================================================
def cost_plus(n_tgt, n_src, C_free, use_ov=False):
    c = Tape(36); c.tag('T')
    # Tape(36) starts with 0..21 live (22 wires) and 22..35 free (14 wires).
    tgt = list(range(n_tgt))
    src = list(range(n_tgt, n_tgt + n_src))
    rem = len(c.free) - C_free
    if rem > 0: c.alloc(rem)
    assert len(c.free) == C_free
    i = len(c.ops)
    if use_ov:
        from folded import overflow
        overflow(c, src, tgt, ONE)
    else:
        plus(c, src, tgt, ONE)
    ops = c.ops[i:]
    f = c.toffolis_exp(ops); r = c.toffolis_exp(c.rev(ops))
    return f, r, f + r

def mul3_inv_zt(c, X, n_zero_top):
    """Exact X -> 3^{-1} X mod 2^n where top n_zero_top bits of X start at 0!"""
    n = len(X)
    # We compute Y = 3^{-1} X in-place: X = 3*Y = Y + 2*Y.
    # Iteratively recover Y[k] from bit k of X:
    # Actually use r3_exp5 / exp3c exact verified version:
    # For k = 0..n-1: Y[k] = X[k] ^ carry_k, and carry_{k+1} = maj(Y[k], Y[k-1], carry_k)
    # Wait: even simpler! `mul3_fwd(Y)` computes `X = Y + (Y << 1)`!
    # So `mul3_inv_zt` is literally the INVERSE of `mul3_fwd` with top bits known 0?
    # Let's check using NW adder `plus(c, X[:-1], X[1:])`!
    # WAIT A SECOND! X -> 3*X is NOT a standard `plus` because src overlaps tgt!
    # Use the exact sequential ripple-carry for `X -> 3*X` and its inverse!
    pass

# Let's price exact `mul3_fwd` (X -> 3*X mod 2^n) and `mul3_inv_zt` (with 2 zero top bits) directly!
def emit_mul3_fwd(c, X):
    """Exact in-place X -> 3*X mod 2^n via ripple carry from LSB? No: MSB-down overwrites nothing?
    Wait: 3*X = X + 2*X. Bit k of (3*X) depends on X[k], X[k-1], carry[k].
    If we compute carries c[1..n-1] forward (c[1] = X[0] & X[1]? Wait: bit 0 is X[0], carry into bit 1 is 0!
    Bit 1 is X[1] ^ X[0], carry into bit 2 is X[1] & X[0]!
    Bit k (k>=2) is X[k] ^ X[k-1] ^ c[k], carry into bit k+1 is maj(X[k], X[k-1], c[k])!).
    We MUST compute all carries BEFORE modifying X, OR uncompute carries using X_new!
    Check: in r3_exp5, mul3_inplace used ripple-carry with pebbling! Let's import & verify exact cost!
    """
    pass

print("=== PART 1: EXACT Tape(36) SINGLE-ROW ADDER COSTS (WITH pebble11) ===")
for desc, nt, ns, cf, ov in [
    ("W9  row (n=9, C=5)",           9, 9, 5, False),
    ("W9  row (n=9, C=4)",           9, 9, 4, False),
    ("W9  ov  (n=8, C=6, before m3)",8, 5, 6, True),
    ("W10 row (n=10, C=4)",         10, 10, 4, False),
    ("W10 row (n=10, C=3)",         10, 10, 3, False),
    ("W10 ov  (n=10, C=4->5)",      10, 8, 4, True),
    ("W10 ov  (n=9, C=5->6)",        9, 6, 5, True),
    ("W10 row (n=9, C=5)",           9, 6, 5, False),
    ("LIFT_ADD (n=11, C=3)",        11, 4, 3, False),
    ("LIFT_ADD (n=11, C=4)",        11, 4, 4, False),
]:
    f, r, t = cost_plus(nt, ns, cf, ov)
    print(f"  {desc:32s}: fwd={f:5.2f} rev={r:5.2f} tot={t:5.2f} T")

# Also test exact mul3_inplace(W9, C=5) and mul3_inplace(W10, C=4) from r3_exp5!
NEON = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(3, str(NEON))
from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace

def price_mul3(n_bits, C_free, inv=False, n_zt=0):
    c = Tape(36); c.tag('M3')
    X = list(range(n_bits))
    rem = len(c.free) - C_free
    if rem > 0: c.alloc(rem)
    i = len(c.ops)
    mul3_inplace(c, X)
    ops = c.ops[i:]
    f = c.toffolis_exp(ops); r = c.toffolis_exp(c.rev(ops))
    return f, r, f + r

for nb, cf in [(9, 5), (9, 4), (10, 4), (10, 3)]:
    f, r, t = price_mul3(nb, cf)
    print(f"  mul3_inplace(n={nb:2d}, C={cf})        : fwd={f:5.2f} rev={r:5.2f} tot={t:5.2f} T")

# ==============================================================================
# PART 2: FULL 3.13M LP OF ZERO-F6-LUT W10 (3*w12) & W9 (3*w11) CANDIDATES!
# ==============================================================================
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
s_bit = Z[1]

w11 = np.full(len(T), 512, dtype=np.int64)
w12 = np.full(len(T), 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)
        if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)

p_l = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]
q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)

# Folded magnitude bits of T (A = MSB of |T|):
# Note: Z[1]=1 for T<0, Z[k]=(~T>>(12-k))&1.
# For T >= 0: Z[1]=0, T = 2047 - sum_{k=2..12} Z[k]*2^{12-k} -> |T| ~ 2047*(1 - ...), so MSB of |T| is ~Z[2]!
# For T <  0: Z[1]=1, T = -1 - sum_{k=2..12} Z[k]*2^{12-k} -> |T| ~ sum Z[k]*2^{12-k}, so MSB of |T| is Z[2]!
# So folded magnitude bits of |T| are: F_k = 1 ^ Z[1] ^ Z[k] (for k=2,3,4,5)!
# Wait: check! At T = 2047: Z[1]=0, Z[2..12]=0 -> F_k = 1 (max magnitude!).
# At T = -2048: Z[1]=1, Z[2..12]=1 -> F_k = 1 (max magnitude!).
# At T = 0: Z[1]=0, Z[2..12]=1 -> F_k = 0 (min magnitude!).
# At T = -1: Z[1]=1, Z[2..12]=0 -> F_k = 0 (min magnitude!).
F2 = 1 ^ Z[1] ^ Z[2]
F3 = 1 ^ Z[1] ^ Z[3]
F4 = 1 ^ Z[1] ^ Z[4]
F5 = 1 ^ Z[1] ^ Z[5]
m3 = (F2 << 2) | (F3 << 1) | F4            # 0..7
m4 = (F2 << 3) | (F3 << 2) | (F4 << 1) | F5 # 0..15
sgn = np.where(Z[1] == 0, 1, -1)            # +1 for T>=0, -1 for T<0

# Exact odd cubic in U-units: 2^27 * (5/2) * X^3 = 20 * u^3!
u3_mag = (m3 + 0.5) / 8.0
u4_mag = (m4 + 0.5) / 16.0
cub3_U = sgn * np.rint(20.0 * (u3_mag ** 3)).astype(np.int64)
cub4_U = sgn * np.rint(20.0 * (u4_mag ** 3)).astype(np.int64)
cub3_V = sgn * np.rint(10.0 * (u3_mag ** 3)).astype(np.int64)
cub4_V = sgn * np.rint(10.0 * (u4_mag ** 3)).astype(np.int64)
print("\n=== ODD CUBIC TABLES (ZERO LUT NEEDED!) ===")
print("  cub3_U mag (3 vars -> 5 bits):", [int(np.rint(20.0*((m+0.5)/8)**3)) for m in range(8)])
print("  cub4_U mag (4 vars -> 5 bits):", [int(np.rint(20.0*((m+0.5)/16)**3)) for m in range(16)])
print("  cub3_V mag (3 vars -> 4 bits):", [int(np.rint(10.0*((m+0.5)/8)**3)) for m in range(8)])
print("  cub4_V mag (4 vars -> 4 bits):", [int(np.rint(10.0*((m+0.5)/16)**3)) for m in range(16)])

# --- W10 Compressor Trees for s13 (wt -1.5 in U), s14 (wt -0.75 in U), s15 (wt -0.375 in U) ---
# Exact 3:2 FA trees:
#   Tree 0: none (0 ANDs)
#   Tree 3 (s13 only, 6 bits -> 3 carries of wt -3 + 0/1 rem):
q_c0 = maj(q_l[0], q_l[1], q_l[2]); q_s0 = q_l[0]^q_l[1]^q_l[2]
q_c1 = maj(q_l[3], q_l[4], q_l[5]); q_s1 = q_l[3]^q_l[4]^q_l[5]
q_c2 = q_s0 & q_s1;                 q_rem = q_s0 ^ q_s1  # 3 ANDs! Exact: -3*(q_c0+q_c1+q_c2) - 1.5*q_rem

#   Tree 6 (s13 + s14, 11 bits -> 6 ANDs!):
r_c0 = maj(r_l[0], r_l[1], r_l[2]); r_s0 = r_l[0]^r_l[1]^r_l[2]
r_c1 = maj(r_s0, r_l[3], r_l[4]);   r_rem = r_s0 ^ r_l[3] ^ r_l[4]  # 2 ANDs!
# Combine (q_s0, q_s1, r_c0, r_c1) -> 2 ANDs? Wait: 4 bits -> 2 carries + 1 rem needs 2 ANDs:
w6_c2 = maj(q_s0, q_s1, r_c0); w6_s = q_s0 ^ q_s1 ^ r_c0
w6_c3 = w6_s & r_c1;           w6_u15 = w6_s ^ r_c1  # TOTAL 6 ANDs!
K_w10_6 = q_c0 + q_c1 + w6_c2 + w6_c3  # wt -3 in U!
# Remaining in U: -1.5*w6_u15 - 0.75*r_rem!

#   Tree 8 (s13 + s14 + s15, 16 bits -> 8 ANDs!):
e0 = maj(t15[0], t15[1], t15[2]); e1 = maj(t15[0]^t15[1]^t15[2], t15[3], t15[4])  # 2 ANDs!
d0 = maj(r_l[0], r_l[1], r_l[2]); rs0 = r_l[0]^r_l[1]^r_l[2]
d1 = maj(r_l[3], r_l[4], e0);     rs1 = r_l[3]^r_l[4]^e0
d2 = maj(rs0, rs1, e1);           u75_8 = rs0 ^ rs1 ^ e1  # 3 ANDs (total 5)
# Combine (q_s0, q_s1, d0, d1, d2) -> 5 bits -> 2 carries + 1 rem in 2 ANDs!
w8_c2 = maj(d0, d1, d2); ds8 = d0 ^ d1 ^ d2
w8_c3 = maj(q_s0, q_s1, ds8); w8_u15 = q_s0 ^ q_s1 ^ ds8  # TOTAL 9 ANDs (2+3+2+2=9)!
K_w10_9 = q_c0 + q_c1 + w8_c2 + w8_c3  # wt -3 in U!

# --- W9 Compressor Tree T13 (13 ANDs, with s15) & T10 (10 ANDs, no s15) ---
p_c0 = maj(p_l[0], p_l[1], p_l[2]); ps0 = p_l[0]^p_l[1]^p_l[2]
p_c1 = maj(ps0, p_l[3], p_l[4]);    p_odd = ps0 ^ p_l[3] ^ p_l[4]
k2_9 = maj(q_c0, q_c1, w8_c2); cs_9 = q_c0 ^ q_c1 ^ w8_c2
k3_9 = maj(cs_9, p_odd, w8_c3); u15_9 = cs_9 ^ p_odd ^ w8_c3
K_w9_13 = p_c0 + p_c1 + k2_9 + k3_9  # 13 ANDs!
k2_10 = maj(q_c0, q_c1, w6_c2); cs_10 = q_c0 ^ q_c1 ^ w6_c2
k3_10 = maj(cs_10, p_odd, w6_c3); u15_10 = cs_10 ^ p_odd ^ w6_c3
K_w9_10 = p_c0 + p_c1 + k2_10 + k3_10  # 10 ANDs!

# Build W10 & W9 candidates (WITH final U[0] = T[0] on W10 so slot frees for 0 T, AND also exact W10 parity!):
def make_w10(K3, u15, u75, cub, sh=0.8, force_t0=True, nonneg=True):
    # In W10, `C_raw = 3*w12 - 3*K3 + cub + tail_rem + const`
    # where `tail_rem = round(-1.5*u15 - 0.75*u75 + frac)`!
    # Notice if force_t0=True, after LIFT we replace U[0] with T[0] (identical to #44: (C_raw & ~1) | t0)!
    base = 3*w12 - 3*K3 + cub
    c_float = float(np.mean(ideal_C + sh - base + 1.5*u15 + 0.75*u75))
    c_int = int(math.floor(c_float))
    c_frac = c_float - c_int
    rem = np.rint(-1.5*u15 - 0.75*u75 + c_frac).astype(np.int64)
    C_raw = base + c_int + rem
    # Notice: in #44, `slot` (bit 0) IS carried into bit 1 during FIVE, then discarded and replaced by t0!
    # So the final `U` is `2*(P + (C_raw >> 1)) + t0` -> effective C_eff = (C_raw & ~1) | t0!
    C_eff = (C_raw & ~1) | t0 if force_t0 else C_raw
    # Check C_eff[2036]: must be <= 3056 for ov=0!
    # Notice! At T = 2036: m4 = 15 (top bin!). Shifting ONLY top bin `cub4[15]` from 18 to 16 fixes C[2036] cleanly!
    return C_eff, C_raw

def make_w9(K3, u15, u75, cubV, sh=0.8):
    base = 3*w11 - 3*K3 + cubV
    c_float = float(np.mean((ideal_C + sh - t0)/2.0 - base + 1.5*u15 + 0.75*u75))
    c_int = int(math.floor(c_float))
    c_frac = c_float - c_int
    rem = np.rint(-1.5*u15 - 0.75*u75 - 0.5*t0 + c_frac).astype(np.int64)
    V = base + c_int + rem
    return 2*V + t0

# Fix top bin of cub4 (m4==15, T>=1920) if C[2036]>=3058:
cub4_U_cap = cub4_U - np.where((Z[1]==0) & (m4==15), 2, 0)
cub3_U_cap = cub3_U - np.where((Z[1]==0) & (m3==7), 2, 0)
cub4_V_cap = cub4_V - np.where((Z[1]==0) & (m4==15), 1, 0)
cub3_V_cap = cub3_V - np.where((Z[1]==0) & (m3==7), 1, 0)

# ALSO test PURE-WALSH W10 & W9 with FIXED exact weights from task-381!
# In W10 (U-units), ideal_C - 3*w12 has:
#   s13 (-1.5), s14 (-0.75), s15 (-0.375)
#   Z1 (-10.0), Z2 (-8.75), Z3 (-4.844), Z4 (-2.481), Z5 (-1.248), Z6 (-0.625)
#   z123 (-3.75), z124 (-1.875), z125 (-0.938), z134 (-0.938)
# Notice: `-10*Z1 - 8.75*Z2 - 4.844*Z3 - 2.481*Z4 - 1.248*Z5 - 0.625*Z6`
#         - 3.75*z123 - 1.875*z124 - 0.938*z125 - 0.938*z134
#   Wait: `-10*Z1 - 9*Z2 - 5*Z3 - 2.5*Z4 - 1.25*Z5 - 4*z123 - 2*z124 - z125 - z134`!
#   Notice that's `20 * u^3`!! So cub4_U ALREADY captures ALL of Z1..Z6 + z123..z134 to 0.3 rms with ONLY 4 ANDs!!

cands = {}
for sh in (0.8, 1.2):
    cands[f"W10_s13_cub3_sh{sh:.1f} (3+2A)"]       = make_w10(q_c0+q_c1+q_c2, q_rem, 0, cub3_U_cap, sh, True)[0]
    cands[f"W10_s13_cub4_sh{sh:.1f} (3+4A)"]       = make_w10(q_c0+q_c1+q_c2, q_rem, 0, cub4_U_cap, sh, True)[0]
    cands[f"W10_s1314_cub3_sh{sh:.1f} (6+2A)"]     = make_w10(K_w10_6, w6_u15, r_rem, cub3_U_cap, sh, True)[0]
    cands[f"W10_s1314_cub4_sh{sh:.1f} (6+4A)"]     = make_w10(K_w10_6, w6_u15, r_rem, cub4_U_cap, sh, True)[0]
    cands[f"W10_s1314_cub4_ex_sh{sh:.1f} (6+4A)"]  = make_w10(K_w10_6, w6_u15, r_rem, cub4_U_cap, sh, False)[0]
    cands[f"W10_s1315_cub3_sh{sh:.1f} (9+2A)"]     = make_w10(K_w10_9, w8_u15, u75_8, cub3_U_cap, sh, True)[0]
    cands[f"W10_s1315_cub4_sh{sh:.1f} (9+4A)"]     = make_w10(K_w10_9, w8_u15, u75_8, cub4_U_cap, sh, True)[0]
    cands[f"W10_s1315_cub4_ex_sh{sh:.1f} (9+4A)"]  = make_w10(K_w10_9, w8_u15, u75_8, cub4_U_cap, sh, False)[0]
    cands[f"W9_T10_cub4_sh{sh:.1f} (10+4A)"]       = make_w9(K_w9_10, u15_10, r_rem, cub4_V_cap, sh)
    cands[f"W9_T13_cub3_sh{sh:.1f} (13+2A)"]       = make_w9(K_w9_13, u15_9,  u75_8, cub3_V_cap, sh)
    cands[f"W9_T13_cub4_sh{sh:.1f} (13+4A)"]       = make_w9(K_w9_13, u15_9,  u75_8, cub4_V_cap, sh)

print("\n=== ACCURACY & C2036 SUMMARY ===")
for nm, C in cands.items():
    e = C - ideal_C
    print(f"  {nm:38s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} minC={C.min():+3d} C2036={C[2036+2048]}")

# Full 3.13M LP at r1=7, f2=2, r2=3, CODE=0123!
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

print("\n=== FULL 3.13M LP (DD7 r1=7, f2=2, r2=3, CODE=0123) ===", flush=True)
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
    print(f"  {nm:38s} | ov={ov} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
