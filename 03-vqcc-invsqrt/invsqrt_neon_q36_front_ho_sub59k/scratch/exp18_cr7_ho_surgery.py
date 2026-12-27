"""Scratch Exp 18: Deep Surgical Audit & Optimization of CR7 HO (134.75 -> <= 115-120 T) on Neon #4's 61,604.69 base!
Checks:
  1. Exact row-by-row & gate-by-gate Toffoli breakdown of work_cr's FIVE (46/49.5), LIFT (13/17.75), RECOVER (8.5).
  2. Exact pebble11 impact on ALL stages of work_cr!
  3. Full 3.13M LP + injectivity + LIFT/RECOVER conflict sweep of simplified bit-0 FIVE variants:
     - Drop g (cube_low), c4, maj_abz, maj_a, maj_b (saving 2..12.5 T in FIVE + extra free wire savings!)
     - Drop/simplify last_word cubic (clock=3 vs clock=4, 1-AND vs 2-AND cubic)
     - Check bias shifts (-4, -3, -2, -1) and A=8 (1-bit unsigned high carry!)
  4. Exact Tape(36) K.Sim-verified prototype of MERGED `last_word + row 4` (100% bit-exact U)!
"""
import sys, math
from pathlib import Path
import numpy as np

WCR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(WCR)); sys.path.insert(1, str(ASTRA))

import core, pebble11
from core import Tape, NW, K
import build as bcr
from oracle import config
from exception import adjust_pre_div2, offset
from numeric import main as main_cr, reference
from router import observable
from fit import solve
from folded import correction

# ==============================================================================
# PART 1: EXACT ROW-BY-ROW AUDIT OF work_cr (AND pebble11 CHECK)
# ==============================================================================
coef = config('root')
c0, d0 = bcr.make(coef, 'root')
print("=== PART 1: work_cr BASELINE STAGE & ROW AUDIT (DIV1, DIV2, FIVE, LIFT, RECOVER) ===")
for tag in ("DIV1", "DIV2", "FIVE", "LIFT"):
    rows = [r for r in c0.rows if r[0] == tag]
    sf = sum(r[6] for r in rows); sb = sum(r[7] for r in rows)
    print(f"  {tag:6s}: {len(rows):2d} rows | row_fwd={sf:6.2f} row_rev={sb:6.2f} row_tot={sf+sb:6.2f} ghost={sb-sf:+6.2f}")
    if tag in ("FIVE", "LIFT"):
        for idx, r in enumerate(rows):
            n = len(r[1]); L = max(0, n - 2 - NW.free_prefix(r[2], n, r[3])); C = r[5]
            print(f"    row {idx}: n={n:2d} L={L:2d} C_fwd={r[4]} C_rev={r[5]} fwd={r[6]:5.2f} rev={r[7]:5.2f} tot={r[6]+r[7]:5.2f}")

# Check pebble11 on work_cr!
_orig = NW.plan
def _bp(L, C):
    mv0, c0_ = _orig(L, C)
    if L >= 1:
        mv1, _ = pebble11.path(L, C)
        if mv1 is not None:
            got = NW.run_moves(L, C, list(mv1))
            if got is not None and got < c0_ - 1e-12:
                return list(mv1), got
    return mv0, c0_
NW.plan = _bp
c1, d1 = bcr.make(coef, 'root')
print(f"\n  pebble11 delta on work_cr: {d0['estimate']:.3f} -> {d1['estimate']:.3f} (diff = {d1['estimate']-d0['estimate']:+.3f} T)")
for s0, s1 in zip(d0['stages'], d1['stages']):
    if abs((s1[3]+s1[4]) - (s0[3]+s0[4])) > 1e-9:
        print(f"    stage {s0[0]:10s}: {s0[3]+s0[4]:.2f} -> {s1[3]+s1[4]:.2f} ({(s1[3]+s1[4])-(s0[3]+s0[4]):+.2f} T)")
NW.plan = _orig

# ==============================================================================
# PART 2: FULL 3.13M LP & COLLISION SWEEP OF CHEAPER CR7 `FIVE` FORMULAS!
# ==============================================================================
N = 3133452; BS = 65536
def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

T = np.arange(-2048, 2048, dtype=np.int64)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
t0 = T & 1

# Exact w12 (even terms i+j <= 12, in U-units: 2048 - sum (Z_i^Z_j) * 2^{13-i-j}, ALL EVEN!)
w12 = np.full(len(T), 2048, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 12:
            w12 -= (Z[i] ^ Z[j]) << (13 - i - j)

# The 6 pairs of i+j==13 (weight -1 in U):
# In folded.py: q4=~(Z4^Z9), q5=~(Z5^Z8), q3=~(Z3^Z10), q6=~(Z6^Z7), q2=~(Z2^Z11), p1=(Z1^Z12)
s13_list = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
s13 = sum(s13_list)

# Exact 3-bit cubic of #44 (clock=4 -> A,B,D = folded top 3 bits):
u4 = sum((1 - 2 * Z[j]) * (2.0 ** (19 - j)) for j in range(1, 5))
cub_full = np.rint(u4**3 / (2**54)).astype(np.int64)  # unsigned mag: 0,0,0,1,1,3,4,7 (signed!)
# Even-only cubic (NO cube_low g! Only upper 2 bits of cub_full: 0,0,0,0,0,2,4,6 or 0,0,0,2,2,2,4,8!)
# Notice: in last_word, `x = A&D` (weight 2 in U), `y = A&B` (weight 4 in U) -> cub_even = sgn*(2*(A&D) + 4*(A&B)) -> 0,0,0,0,0,2,4,6!
A = 1 ^ Z[1] ^ Z[2]; B = 1 ^ Z[1] ^ Z[3]; D = 1 ^ Z[1] ^ Z[4]
sgn = np.where(Z[1] == 0, 1, -1)
cub_2A_even = sgn * (4 * (A & B) + 2 * (A & D))            # 0,0,0,0,0,2,4,6 (ONLY 2 ANDs: x,y; ZERO g/cube_low!)
cub_1A_even = sgn * (4 * (A & B))                          # 0,0,0,0,0,0,4,4 (ONLY 1 AND: y!)
cub_2A_alt  = sgn * (4 * (A & B) + 2 * (A & (B | D)))      # 0,0,0,0,0,2,6,6 (2 ANDs!)
cub_3A_alt  = sgn * (6 * (A & B) + 2 * (A & D) - 2*(A&B&D))# 0,0,0,0,0,2,6,6
# Check exact baseline h_ref = spec(8, 13, 4, -3, 0):
h_ref = correction()

def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)

# Check EXACT bit-0 sum of work_cr:
#   h_raw = w12 - s13 + cub_full - 3; h = (h_raw & ~1) | t0
#   Note: in work_cr, `h_raw` has 6 pairs of s13 (wt -1) + cub_full&1 (wt +1) - 3!
#   Taking floor(h_raw / 2) in P-units adds `maj_a + maj_b + maj_abz + c4` (5 ANDs: g, c4, maj_a, maj_b, maj_abz)!
# Now build cheaper bit-0 approximations (ALL keeping `h & 1 == t0` so c0 = U[0]^U[8] is STILL 0 T!):
q_n = [1 - b for b in s13_list]  # q_n[0]=~(Z1^Z12)... wait: sum(q_n) = 6 - s13 -> floor((sum(q_n) + ...)/2)
# Exact 2-AND compression of s13 (drop g, c4, maj_abz -> SAVES 3 ANDs = -6.0 T + extra free wires = -7.5 T!):
ma = maj(s13_list[0], s13_list[1], s13_list[2]); sa = s13_list[0]^s13_list[1]^s13_list[2]
mb = maj(s13_list[3], s13_list[4], s13_list[5]); sb = s13_list[3]^s13_list[4]^s13_list[5]
mc = sa & sb  # 3rd AND -> exact floor(s13/2) = ma + mb + mc!
# Note: -s13 = -2*(ma + mb + mc) - (sa ^ sb)!
# Wait: compare `3` ANDs (exact s13, NO g/c4! -> saves 2 ANDs = -4.0 T + row 4 C=4->5 = -0.5 T -> -4.5 T!):
#   `2` ANDs (ma + mb + sa, NO mc/g/c4! -> saves 3 ANDs = -6.0 T + ghosts!):
#   `1` AND  (ma + s13_list[3] + s13_list[4]? -> saves 4 ANDs = -8.0 T!):
#   `0` ANDs (3 single pairs at wt -2 in U! -> saves 5 ANDs = -10.0 T + ghosts = -12.5 T!):

cands = {
    "BASE_ref (5 bit0 A, 2 cub A)":       h_ref,
    "NO_g_c4_exact_s13 (3 bit0 A, -4.5T)": (w12 - 2*(ma + mb + mc) + cub_2A_even - 2) | t0,
    "NO_g_c4_s13_sh-4  (3 bit0 A, -4.5T)": (w12 - 2*(ma + mb + mc) + cub_2A_even - 4) | t0,
    "2A_s13_ma_mb_sa   (2 bit0 A, -7.0T)": (w12 - 2*(ma + mb + sa) + cub_2A_even - 2) | t0,
    "2A_s13_ma_mb_sh-4 (2 bit0 A, -7.0T)": (w12 - 2*(ma + mb)      + cub_2A_even - 4) | t0,
    "2A_s13_ma_mb_sh-2 (2 bit0 A, -7.0T)": (w12 - 2*(ma + mb)      + cub_2A_even - 2) | t0,
    "0A_s13_3pairs_sh0 (0 bit0 A,-12.5T)": (w12 - 2*(s13_list[0]+s13_list[1]+s13_list[2]) + cub_2A_even) | t0,
    "0A_s13_3pairs_sh-2(0 bit0 A,-12.5T)": (w12 - 2*(s13_list[0]+s13_list[1]+s13_list[2]) + cub_2A_even - 2) | t0,
    "0A_s13_drop_all_sh-6 (0 A,  -12.5T)": (w12 + cub_2A_even - 6) | t0,
    "0A_s13_drop_all_sh-8 (0 A,  -12.5T)": (w12 + cub_2A_even - 8) | t0,
    "3A_s13_cub1A_sh-4 (3+1 A,   -6.5T)":  (w12 - 2*(ma + mb + mc) + cub_1A_even - 4) | t0,
    "2A_s13_cub1A_sh-4 (2+1 A,   -9.0T)":  (w12 - 2*(ma + mb + sa) + cub_1A_even - 2) | t0,
    "3A_s13_no_cub_sh-4(3+0 A,  -10.5T)":  (w12 - 2*(ma + mb + mc) - 4) | t0,
    # Also test exact s13 + cub_2A_alt (0,0,0,0,0,2,6,6):
    "3A_s13_cubAlt_sh-2(3+2 A,   -4.5T)":  (w12 - 2*(ma + mb + mc) + cub_2A_alt - 2) | t0,
    "3A_s13_cubAlt_sh-4(3+2 A,   -4.5T)":  (w12 - 2*(ma + mb + mc) + cub_2A_alt - 4) | t0,
    "2A_s13_cubAlt_sh-2(2+2 A,   -7.0T)":  (w12 - 2*(ma + mb + sa) + cub_2A_alt - 2) | t0,
}

# Precompute work_cr frontend (adjust_pre_div2) across all 3,133,452 inputs!
print("\n=== PART 2: FULL 3.13M LP + INJECTIVITY + CARRY-CONFLICT SWEEP ===", flush=True)
k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); p_all = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    kr, qi, P, _, _ = adjust_pre_div2(x)
    k_all[sl] = kr; q_all[sl] = qi; p_all[sl] = P
    tv, tt = reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

P_reach = np.unique(p_all.astype(np.int64))
P_full  = np.arange(-262144, 262144, dtype=np.int64)

for nm, htab in cands.items():
    # Check injectivity on reachable P AND full sign-preserving P!
    u_r = 2 * P_reach + htab[(P_reach >> 7) + 2048]
    coll_r = len(u_r) - len(np.unique(u_r))
    ov_r = int(np.sum((u_r >= 524288) | (u_r < -524288) | ((u_r ^ P_reach) < 0)))
    # Carry range & LIFT (5v) & RECOVER (7v) conflicts on reachable P!
    c_r = (u_r >> 8) - (P_reach >> 7)
    t_pre = P_reach >> 7; t_post = u_r >> 8
    z3_pre = ((t_pre ^ (t_pre >> 11)) >> 8) & 7
    z3_post = ((t_post ^ (t_post >> 11)) >> 8) & 7
    kl_pre = (z3_pre << 2) | (c_r & 3)
    kl_post = (z3_post << 2) | (c_r & 3)
    h_r = c_r >> 2
    kl_both = np.concatenate([kl_pre, kl_post]); h_both = np.concatenate([h_r, h_r])
    conf_L = len(np.unique((kl_both << 3) | (h_both + 2))) - len(np.unique(kl_both))
    z5_post = ((t_post ^ (t_post >> 11)) >> 6) & 31
    kr_key = (z5_post << 2) | (((u_r >> 7) & 1) << 1) | (c_r & 1)
    conf_R = len(np.unique((kr_key << 1) | ((c_r >> 1) & 1))) - len(np.unique(kr_key))

    # Full 3.13M LP!
    mask = np.empty(N, np.int64); err = np.empty(N, np.int64)
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
        k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64); p = p_all[sl].astype(np.int64)
        u = np.clip(2 * p + htab[(p >> 7) + 2048], -524288, 524287)
        y, _ = main_cr(q, u)
        w = observable(y, k)
        mask[sl] = w & ((1 << 33) - 1)
        err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
    fitres = solve(mask, err, tr_tol, 33, bound=1e13)
    m = int(fitres['fit']['margin'])
    crot = price_rot(33, m, baseT=2)
    drot = (crot - 234.99) if crot else None
    print(f"  {nm:36s} | coll={coll_r:2d} ov={ov_r:2d} c=[{c_r.min():+2d},{c_r.max():2d}] Lc={conf_L:2d} Rc={conf_R:2d} | bad={fitres['fit']['bad']:6d} m={m:11d} dRot={str(round(drot,2) if drot is not None else None):>6s}", flush=True)
