"""Scratch Exp 17: Quick 10-second check of:
  1. DD7 Front with pebble11 + undo_first_row + last_carry_only + affine_erase on r1 in {6,7,8}, r2 in {1,2,3} (f2=2)!
  2. Full 3.13M LP margin of DD7 (r1=7, f2=2, r2=1,2,3) with ideal_C and with T10_u375_cub5H!
  3. Exact min-AND synthesis (via work/minand_struct.py CaDiCaL) of:
       - cub5U (5 vars -> 5 bits: [0..19], capped at 17 on m5=31)
       - b_tail (5 vars -> 2 bits)
       - DD7 LIFT (6 vars -> 2 unsigned bits h0, h1!)
       - DD7 RECOVER (7/8 vars -> 1 bit c1!)
"""
import sys, math
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(ASTRA)); sys.path.insert(3, str(WS))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38
import core, pebble11
from core import Tape, NW, K
from scratch.exp5b_dd7_div_compress import divider_opt
from affine_erase import find as aff_find, rewrite as aff_rewrite
from build import simplify

# Fixed pebble11 patch!
_orig = NW.plan
def _bp(L, C):
    mv0, c0 = _orig(L, C)
    if L >= 1:
        mv1, _ = pebble11.path(L, C)
        got = NW.run_moves(L, C, list(mv1))
        if got is not None and got < c0 - 1e-12:
            return list(mv1), got
    return mv0, c0
NW.plan = _bp

def price_dd7_front(r1, r2, use_uf=True):
    c = Tape(36)
    X = list(range(22))
    c.tag("NORM"); F = core.norm_root.st_norm(c, X)
    c.tag("ROOT"); core.root.st_root(c, X, 7)
    c.tag("CENTRE"); core.root.st_centre(c, X, 7)
    delta, v = X[:15], X[15:]
    c.tag("DIV1")
    ext = c.alloc()[0]; c.cx(delta[-1], ext)
    D = divider_opt(c, delta + [ext], v, 5, 5, 18, rule=r1, offset=0, last_carry_only=True, undo_first_row=use_uf)
    c.tag("DIV2")
    for w in D: c.x(w)
    ext2 = c.alloc()[0]; c.cx(D[-1], ext2)
    P = divider_opt(c, D + [ext2], v, 8, 2, 18, rule=r2, offset=0, last_carry_only=True, undo_first_row=use_uf)
    raw = c.toffolis_exp()
    # Count post affine_erase!
    undo = c.rev(c.ops)
    c.ops.extend(undo)
    kmx = K.kmx_text(c, list(range(22)))
    lines = kmx.splitlines()
    while True:
        a = simplify(lines)
        if len(a) == len(lines): break
        lines = a
    hits = aff_find(lines)
    # Wait: raw is fwd+rev? No, c.toffolis_exp() before undo is ONLY fwd!
    st = c.summary()
    f_tot = sum(x[3] for x in st); b_tot = sum(x[4] for x in st)
    d1 = sum(x[3]+x[4] for x in st if x[0] == "DIV1")
    d2 = sum(x[3]+x[4] for x in st if x[0] == "DIV2")
    print(f"  DD7 Front r1={r1} r2={r2} uf={int(use_uf)}: raw={f_tot+b_tot:6.2f} (DIV1={d1:6.2f}, DIV2={d2:6.2f}) aff_hits={len(hits):2d} POST={f_tot+b_tot-len(hits):6.2f}")

print("=== PART 1: EXACT DD7 FRONT COSTS WITH pebble11 + undo_first + last_carry_only + affine_erase ===")
for r1, r2, uf in [(7, 3, False), (7, 3, True), (7, 2, True), (7, 1, True), (6, 2, True)]:
    price_dd7_front(r1, r2, uf)

# PART 2: Check 3.13M LP for r2 = 1, 2, 3 at r1 = 7, f2 = 2 with ideal_C AND with T10_u375_cub5H!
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
maj = lambda a, b, c: (a & b) ^ (a & c) ^ (b & c)
d0_n = maj(r_l[0], r_l[1], r_l[2]); d1_n = maj(r_l[0]^r_l[1]^r_l[2], r_l[3], r_l[4]); u375_n = r_l[0]^r_l[1]^r_l[2]^r_l[3]^r_l[4]
q_c0 = maj(q_l[0], q_l[1], q_l[2]); q_s0 = q_l[0]^q_l[1]^q_l[2]
q_c1 = maj(q_l[3], q_l[4], q_l[5]); q_s1 = q_l[3]^q_l[4]^q_l[5]
c2_10 = maj(q_s0, q_s1, d0_n); tmp10 = q_s0 ^ q_s1 ^ d0_n
c3_10 = tmp10 & d1_n;          u75_10 = tmp10 ^ d1_n
p_c0 = maj(p_l[0], p_l[1], p_l[2]); ps0 = p_l[0]^p_l[1]^p_l[2]
p_c1 = maj(ps0, p_l[3], p_l[4]);    p_odd = ps0 ^ p_l[3] ^ p_l[4]
k2_10 = maj(q_c0, q_c1, c2_10); s_10 = q_c0 ^ q_c1 ^ c2_10
k3_10 = maj(s_10, p_odd, c3_10); u15_10 = s_10 ^ p_odd ^ c3_10
K_10  = p_c0 + p_c1 + k2_10 + k3_10
F2, F3, F4, F5, F6 = 1^Z[1]^Z[2], 1^Z[1]^Z[3], 1^Z[1]^Z[4], 1^Z[1]^Z[5], 1^Z[1]^Z[6]
sgn = np.where(Z[1] == 0, 1, -1)
m5 = (F2<<4)|(F3<<3)|(F4<<2)|(F5<<1)|F6
cub5_U_c1 = sgn * np.rint(20.0 * (((m5 + 0.5)/32.0)**3)).astype(np.int64) - np.where((Z[1]==0) & (m5==31), 2, 0)
ci = cub5_U_c1 >> 1; ch = cub5_U_c1 & 1
V_real = 3*w11 - 3*K_10 + ci - 1.5*u15_10 - 0.75*u75_10 - 0.375*u375_n + 0.5*ch
c_float = float(np.mean((ideal_C + 0.7)/2.0 - V_real))
c_int = int(math.floor(c_float)); c_frac = c_float - c_int
b_tail = np.rint(-1.5*u15_10 - 0.75*u75_10 - 0.375*u375_n + 0.5*ch - 0.5*t0 + c_frac).astype(np.int64)
C_T10 = 2 * (3*w11 - 3*K_10 + ci + c_int + b_tail) + t0

print("\n=== PART 2: FULL 3.13M LP FOR r2 = 3, 2, 1 AT r1 = 7, f2 = 2 ===", flush=True)
k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); a_all = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a_, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 7)
    k_all[sl] = k; q_all[sl] = q; a_all[sl] = a_
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

for r2 in (3, 2, 1):
    mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64); d = 2*q + 1
        p_, _ = a38.div(d, 7, ~a_all[sl].astype(np.int64), 8, 18, 2, 0, r2)
        p = p_ ^ CODE[np.maximum(0, k - 7)]
        u = 2 * p + C_T10[(p >> 7) + 2048]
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
    print(f"  r1=7 f2=2 r2={r2} (T10_cub5H) | ov={ov} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
