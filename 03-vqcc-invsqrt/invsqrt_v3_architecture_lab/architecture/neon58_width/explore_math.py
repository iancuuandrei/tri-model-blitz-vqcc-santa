import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys, json, time
from pathlib import Path
import numpy as np

t0 = time.time()
HERE = Path(__file__).resolve().parent
F36 = HERE / "fusion36_copy"
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

import core, oracle, angles, idle, numeric, folded, router, exception
import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from vendor import imodel as M

def section(title):
    print(f"\n{'='*76}\n[{time.time()-t0:5.1f}s] {title}\n{'='*76}", flush=True)

N = 3133452
h_cor = folded.correction()
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

# ============================================================================
# 1. FULL-DOMAIN U ENVELOPE ON FUSION36 -> CHECK BM_12 (32 LIVE) & BM_11 (31 LIVE)!
# ============================================================================
section("1. FULL-DOMAIN U ENVELOPE & CENTERED BM_12 (32 LIVE) vs BM_11 (31 LIVE)")
u_min = np.full(128, 10**9, dtype=np.int64)
u_max = np.full(128, -10**9, dtype=np.int64)
# Split by U[19] (sign of U: sU=0 means U>=0, sU=1 means U<0)
u_min_s = np.full((128, 2), 10**9, dtype=np.int64)
u_max_s = np.full((128, 2), -10**9, dtype=np.int64)

for s in range(1, N + 1, 262144):
    xs = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
    k, q, P, _, _ = exception.adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    u_adj = u ^ idle.folded_bit(q, u, k)
    v = q - 128
    sU = (u_adj < 0).astype(np.int64)
    np.minimum.at(u_min, v, u_adj)
    np.maximum.at(u_max, v, u_adj)
    idx = v * 2 + sU
    np.minimum.at(u_min_s.ravel(), idx, u_adj)
    np.maximum.at(u_max_s.ravel(), idx, u_adj)

print(f"Global u_adj range: [{u_min.min()}, {u_max.max()}]")

# Check BM_12 valid Q0(v) in [64..127] (32 live wires: reg[0..21] + v[0..6] + F[0..2])
Q12_lo = np.zeros(128, dtype=np.int64)
Q12_hi = np.zeros(128, dtype=np.int64)
for v in range(128):
    d = int(ds[v])
    lo_b = max(-4096 * d, -(1 << 21))
    hi_b = min(4096 * d, 1 << 21)
    opts = [Q for Q in range(64, 128)
            if (1 << 27) + int(u_min[v]) - Q * 4096 * d >= lo_b
            and (1 << 27) + int(u_max[v]) - Q * 4096 * d < hi_b]
    assert opts, f"BM12 infeasible at v={v}"
    Q12_lo[v], Q12_hi[v] = min(opts), max(opts)

print(f"BM_12 (0 U-bits, 32 live): FEASIBLE for all 128 v! choices=1: {int(np.sum(Q12_lo==Q12_hi))}, choices>=2: {int(np.sum(Q12_hi>Q12_lo))}")

# Check BM_12 with 1 sign bit sU = U[19]: CAN ALL Q0(v, sU) BE ODD?! (Eliminates p(v)*d!)
odd12_ok = 0
odd12_bad = []
Q12_odd_s = np.zeros((128, 2), dtype=np.int64)
for v in range(128):
    d = int(ds[v])
    lo_b = max(-4096 * d, -(1 << 21))
    hi_b = min(4096 * d, 1 << 21)
    for su in (0, 1):
        opts = [Q for Q in range(65, 128, 2)
                if (1 << 27) + int(u_min_s[v, su]) - Q * 4096 * d >= lo_b
                and (1 << 27) + int(u_max_s[v, su]) - Q * 4096 * d < hi_b]
        if opts:
            odd12_ok += 1
            Q12_odd_s[v, su] = opts[0]
        else:
            odd12_bad.append((v, su, int(u_min_s[v, su]), int(u_max_s[v, su])))
print(f"BM_12 ALL-ODD Q0(v, U[19]): {odd12_ok}/256 feasible, bad={len(odd12_bad)}: {odd12_bad[:8]}")

# Check BM_11 with 1 sign bit sU = U[19] (31 live wires: reg[0..20] + v[0..6] + F[0..2] -> C=4 at Q35!)
bm11_ok = 0
bm11_bad = []
Q11_lo = np.zeros((128, 2), dtype=np.int64)
Q11_hi = np.zeros((128, 2), dtype=np.int64)
for v in range(128):
    d = int(ds[v])
    lo_b = max(-2048 * d, -(1 << 20))
    hi_b = min(2048 * d, 1 << 20)
    for su in (0, 1):
        opts = [Q for Q in range(128, 256)
                if (1 << 27) + int(u_min_s[v, su]) - Q * 2048 * d >= lo_b
                and (1 << 27) + int(u_max_s[v, su]) - Q * 2048 * d < hi_b]
        if opts:
            bm11_ok += 1
            Q11_lo[v, su], Q11_hi[v, su] = min(opts), max(opts)
        else:
            bm11_bad.append((v, su))
print(f"BM_11 (1 U-bit U[19], 31 live!! C=4 at Q35!!): {bm11_ok}/256 feasible, bad={len(bm11_bad)}: {bm11_bad[:8]}")

# Check BM_11 with 2 U-bits (U[18..19]) just in case!
if bm11_bad:
    print("  BM_11 with U[19] had failures; checking why...")
else:
    print(f"  BM_11 Q11 range: [{Q11_lo.min()}, {Q11_hi.max()}], avg choices={(Q11_hi-Q11_lo+1).mean():.2f}")

# ============================================================================
# 2. TEST EXECUTABLE BM_11 BODY + TAIL ON Tape(34 / 35 / 36) (31 LIVE WIRES!)
# ============================================================================
section("2. EXECUTABLE BM_11 (t=10..0) + BM_TAIL (j=1..7) ON Tape(34/35/36) [31 LIVE WIRES]")
def build_bm11_body(width):
    c = core.Tape(width)
    c.reclaim(list(range(22, 31)))  # 0..20 = reg (21), 21..27 = v (7), 28..30 = F (3) -> 31 live!
    reg = list(range(21))
    v = list(range(21, 28))
    F = list(range(28, 31))
    src = [core.ONE] + v + [core.ONE]
    c.tag("BM11")
    for t in range(10, -1, -1):
        core.row(c, reg[t + 10], src, reg[t : t + 10])
    c.tag("BM11_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2: ref = s
        low = int(j == 7)
        win = reg[low : 10 - j]
        sub = src[j + low :]
        for w in win: c.xor(w, core.ONE, s)
        if j == 3:
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            core.plus(c, [a] + sub, [b] + win, s)
            c.xor(s, a, ref); c.xor(b, s, ref)
        else:
            if j == 2: c.x(s)
            core.plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2: c.x(s)
        for w in win: c.xor(w, core.ONE, s)
    return c, list(c.ops), c.rev(list(c.ops))

for W in (34, 35, 36):
    c11, f11, r11 = build_bm11_body(W)
    sm = c11.summary()
    ft = sum(x[3] for x in sm); rt = sum(x[4] for x in sm)
    print(f"  Tape({W}) [C_free={W-31}]: peak={c11.peak:2d} | BM11+TAIL fwd={ft:6.2f}, rev={rt:6.2f}, tot={ft+rt:6.2f} T (vs f36 313.00: {ft+rt-313.0:+6.2f} T)")

# ============================================================================
# 3. ANALYZE DIRECT B(v) = 32768 - Q0(v)*d AND AFFINE/ARITHMETIC Q0(v) STRUCTURE
# ============================================================================
section("3. ARITHMETIC / BOOLEAN COMPLEXITY OF B(v) AND Q0(v) FOR BM_12")
# Check ALL choices of Q0(v) in [Q12_lo, Q12_hi] for:
#  (a) Simple affine-slope PWL (power-of-two slopes S in {1, 1/2, 1/4, 3/4, 3/8}!)
#  (b) Direct B(v) = 32768 - Q0(v)*d GF(2) bilinear rank on 3x4 split (v[4..6] vs v[0..3])!
for nseg in (4, 8, 16):
    w = 128 // nseg
    # Test slopes s / 8 with s in {0, 1, 2, 3, 4, 6, 8} (all <= 2-bit popcount!)
    sols = []
    ok = True
    for seg in range(nseg):
        v0 = seg * w
        found = None
        for sh, sls in [(0, [0, 1]), (1, [1]), (2, [1, 2, 3]), (3, [2, 3, 4, 5, 6, 8])]:
            for sl in sls:
                amin = max((int(Q12_lo[v0 + vl]) << sh) + sl * vl for vl in range(w))
                amax = min(((int(Q12_hi[v0 + vl]) + 1) << sh) - 1 + sl * vl for vl in range(w))
                if amin <= amax:
                    found = (sh, sl, amin, amax)
                    break
            if found: break
        if not found: ok = False
        sols.append(found)
    print(f"Power-of-2/2-bit-slope PWL Q0(v) with {nseg:2d} segments: feasible={ok}")
    if ok:
        for seg, sol in enumerate(sols):
            print(f"  seg {seg:2d}: Q = ({sol[2]}..{sol[3]} - {sol[1]}*vl) >> {sol[0]}")

# Check GF(2) bilinear rank of B(v) (9 bits) and Q0(v) (6 bits) across 3x4 split!
# For a fixed Q0_opt:
Q0_mid = (Q12_lo + Q12_hi) // 2
B_mid = 32768 - Q0_mid * ds  # signed 9-bit in [-255, +255]
print(f"\nB_mid(v) = 32768 - Q0_mid*d range: [{B_mid.min()}, {B_mid.max()}]")
# Build 8 x (16 * 9) matrix over GF(2) for B_mid (split v[4..6] vs v[0..3]) and 16 x (8 * 9) (v[3..6] vs v[0..2])!
def gf2_rank(mat):
    M = mat.copy() & 1
    r, c = M.shape
    rk = 0
    for col in range(c):
        piv = -1
        for row in range(rk, r):
            if M[row, col]:
                piv = row; break
        if piv < 0: continue
        if piv != rk: M[[rk, piv]] = M[[piv, rk]]
        for row in range(r):
            if row != rk and M[row, col]:
                M[row] ^= M[rk]
        rk += 1
    return rk

for name, arr, nbits in [("Q0_mid - 64 (6b)", Q0_mid - 64, 6), ("B_mid & 511 (9b)", B_mid & 511, 9)]:
    # Per-bit rank of 8x16 matrix (hi=v[4..6], lo=v[0..3])
    bit_ranks = []
    cols_all = []
    for b in range(nbits):
        T = ((arr >> b) & 1).reshape(8, 16)
        bit_ranks.append(gf2_rank(T))
        cols_all.append(T)
    print(f"  {name}: 8x16 per-bit GF(2) ranks = {bit_ranks} (sum={sum(bit_ranks)}), joint 8x{16*nbits} rank={gf2_rank(np.hstack(cols_all))}")
    # Also check ANF degrees per bit
    anf_info = []
    for b in range(nbits):
        f = ((arr >> b) & 1).copy()
        for i in range(7):
            st = 1 << i
            for j in range(0, 128, 2 * st):
                f[j+st:j+2*st] ^= f[j:j+st]
        degs = [bin(m).count("1") for m in range(128) if f[m]]
        anf_info.append((max(degs) if degs else 0, len(degs)))
    print(f"  {name}: ANF (max_deg, n_terms) per bit = {anf_info}")

# ============================================================================
# 4. CHECK LINEAR-DIVIDER FOLDED ALGEBRAIC CORRECTION (3/2 P^2 + 5/4 P^3, NO W12!)
# ============================================================================
section("4. FAMILY-C ALGEBRAIC FOLDED CORRECTION FOR LINEAR DIVIDERS (NO W12, NO LUT!)")
# Load linear divider model from new_linear / next to test exact algebraic folded h_lin(P>>7)!
# First compute exact linear divider (DIV1 + DIV2) on a representative sample + witnesses!
def linear_div12(xs):
    """Exact linear DIV1 (f=5) + DIV2 (from new_linear / next) without modifying any shared file."""
    k, n, q, dr = M.norm_root(xs)
    # Handle x = 1, 2, 3 special normalization from fusion36/exception.py!
    # Wait: check fusion36/exception.py for exact x=1,2,3!
    d = 2 * q + 1
    # In new_linear: n = x * 4^k, q = floor(sqrt(n)/8), d = 2q+1, Delta = n - 16*d^2 = dr!
    # Wait: check if M.norm_root returns dr = n - 16*d^2 (or n - (4d)^2)!
    # Let's check directly:
    Delta = n - 16 * d * d
    # Ideal DIV1: s = -floor(4096*Delta/d) - 1? Wait: let's check exact new_linear recurrence!
    return k, n, q, d, Delta

x_chk = np.array([1, 2, 3, 4, 15, 16, 100, 1000, 521286, 3133452], dtype=np.int64)
k_c, n_c, q_c, dr_c = M.norm_root(x_chk)
print("Check M.norm_root(x): dr == n - 16*(2q+1)^2 ?", np.array_equal(dr_c, n_c - 16*(2*q_c+1)**2))
print("  dr sample:", dr_c.tolist())

# Test exact folded algebraic formula for U_lin = 2*P + h_lin(P >> 7):
# In fusion36 (hsearch.py):
#   t = P >> 7 in [-2048, 2047] (12 bits)
#   z(1) = (t < 0), z(i) = (~t >> (12 - i)) & 1  for i = 2..12
#   w_quad = 2048 - sum_{1<=i<j<=12, i+j<=13} (z(i) ^ z(j)) << (13 - i - j)
#   Note: w_quad approximates 2 * (P/2^19)^2 * 2^11? Let's check exact scale!
t_arr = np.arange(-2048, 2048, dtype=np.int64)
def z_fn(i):
    return (t_arr < 0).astype(np.int64) if i == 1 else (~t_arr >> (12 - i)) & 1

w_f36 = np.full(4096, 2048, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 13:
            w_f36 -= (z_fn(i) ^ z_fn(j)) << (13 - i - j)
# Check what w_f36 equals as a function of t!
P_mid = t_arr * 128 + 64
p_real = P_mid / float(1 << 25)  # wait: P in [-2^18, 2^18), so P / 2^25 in [-2^-7, 2^-7]
# In U_lin = 2*P + (3/2)*P^2/2^25 + (5/4)*P^3/2^50:
# Notice 2^18^2 / 2^25 = 2^36 / 2^25 = 2^11 = 2048!!
# So P^2 / 2^25 at |P| = 2^18 is 2048!!
# Check w_f36 vs (P_mid^2 / 2^25)!
exact_sq = (P_mid.astype(np.float64) ** 2) / float(1 << 25)
print(f"w_f36 vs P^2/2^25: max diff = {np.max(np.abs(w_f36 - exact_sq)):.3f}, mean diff = {np.mean(w_f36 - exact_sq):.3f}")
# NOW CHECK (3/2)*P^2/2^25 = w_f36 + (w_f36 >> 1)!!
w_3half = w_f36 + (w_f36 >> 1)
exact_3half = 1.5 * exact_sq
print(f"w_f36 + (w_f36>>1) vs 1.5*P^2/2^25: max diff = {np.max(np.abs(w_3half - exact_3half)):.3f}")
# Check cubic term (5/4)*P^3/2^50:
exact_cub_lin = 1.25 * (P_mid.astype(np.float64) ** 3) / float(1 << 50)
print(f"1.25*P^3/2^50 range: [{exact_cub_lin.min():.3f}, {exact_cub_lin.max():.3f}]")
# Compare with fusion36 cubic:
u_c = sum((1 - 2 * z_fn(j)) * 2.0 ** (19 - j) for j in range(1, 5))
cub_f36 = np.rint(u_c ** 3 / 2**54).astype(np.int64)
print(f"f36 cub range: [{cub_f36.min()}, {cub_f36.max()}] vs 1.25*P^3/2^50: max diff={np.max(np.abs(1.25*(u_c**3/2**50) - exact_cub_lin)):.3f}")
# Wait: 2^18^3 / 2^50 = 2^54 / 2^50 = 16! So 1.25*P^3/2^50 is in [-20, +20] (vs f36 in [-7, +7]!).
# Wait: in f36, u^3 / 2^54 = (2*P)^3 / 2^54 = P^3 / 2^51 -> range [-8, +8] (coeff = 1/2 = 0.5, NOT 1.0!!).
# Wait why? Because in f36, DIV1 is root continuation so U_f36 = 2*P + P^2/2^25 + (1/2)*P^3/2^50!
# Let's check exact difference between 1.5*w + 1.25*cub and ideal 2^27*((1 - p/2^25)^(-1/2) - 1) - 2*p!
ideal_h_lin = (1 << 27) * ((1.0 - P_mid / float(1 << 25)) ** (-0.5) - 1.0) - 2.0 * P_mid
# Compute algebraic 3/2 * w_folded + cub_folded (using ONLY 3 top folded bits or 4 top folded bits for cubic!)
u4 = sum((1 - 2 * z_fn(j)) * 2.0 ** (18 - j) for j in range(1, 5)) # ~ P
cub_lin4 = np.rint(1.25 * (u4 ** 3) / float(1 << 50)).astype(np.int64)
h_alg_lin = w_f36 + (w_f36 >> 1) + cub_lin4
print(f"ALGEBRAIC h_lin (w + w>>1 + cub4) vs ideal_h_lin: max err = {np.max(np.abs(h_alg_lin - ideal_h_lin)):.3f} U-units (tol ~ 12-16 U-units!)")
# Check with ONLY 3-bit magnitude (A, B, D) like f36!!
u3 = sum((1 - 2 * z_fn(j)) * 2.0 ** (18 - j) for j in range(1, 4))
cub_lin3 = np.rint(1.25 * (u3 ** 3) / float(1 << 50)).astype(np.int64)
h_alg_lin3 = w_f36 + (w_f36 >> 1) + cub_lin3
print(f"ALGEBRAIC h_lin (w + w>>1 + cub3) vs ideal_h_lin: max err = {np.max(np.abs(h_alg_lin3 - ideal_h_lin)):.3f} U-units!")
print(f"  distinct |cub_lin3| values (8 bins): {np.unique(np.abs(cub_lin3)).tolist()}")
# Check how many rows w + (w>>1) actually needs if truncated to i+j <= 13 and i+j <= 12!
w_half = np.full(4096, 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 12:
            w_half -= (z_fn(i) ^ z_fn(j)) << (12 - i - j)
h_alg_7row = w_f36 + w_half + cub_lin4
print(f"ALGEBRAIC 7-row (i+j<=13 + i+j<=12 + cub4) vs ideal_h_lin: max err = {np.max(np.abs(h_alg_7row - ideal_h_lin)):.3f} U-units!")
print(f"  h_alg_7row range: [{h_alg_7row.min()}, {h_alg_7row.max()}]")
# WAIT: CAN WE MERGE w_f36 + w_half INTO FEWER ROWS USING SIGNED-DIGIT / CARRY-FREE FORM?!
# Wait: for each pair (i,j):
#   In w_f36:  -(z_i ^ z_j) * 2^(13 - i - j)
#   In w_half: -(z_i ^ z_j) * 2^(12 - i - j)
#   Total coeff of -(z_i ^ z_j) is 3 * 2^(12 - i - j) = (4 - 1) * 2^(12 - i - j)!!
#   Wait: 3 = 4 - 1 = 2 + 1 -> SAME 2 bits per pair, i.e., for each row i:
#     row_i(z) = sum_{j=i+1}^{12-i} (z_i ^ z_j) 2^(12 - i - j)
#   We want 3 * row_i(z) = 2 * row_i(z) + row_i(z)!!
#   WAIT A SECOND!! Notice i=4 has ONLY j=5,6,7,8 (4 bits!) -> 2*row_4 + row_4 has overlaps only on 3 bits!
#   Wait: check the MAX LIFT C = (U >> 7) - (P >> 6) or ((2*P + h) >> 8) - (P >> 7)!
P_all = np.arange(-262144, 262144, dtype=np.int64)
h_par = h_alg_7row.copy()
h_par ^= (h_par ^ t_arr) & 1
U_lin_all = 2 * P_all + h_par[(P_all >> 7) + 2048]
T_old = (P_all >> 7) & 4095
T_new = (U_lin_all >> 8) & 4095
lift_lin = (T_new - T_old) & 4095
lift_lin = np.where(lift_lin >= 2048, lift_lin - 4096, lift_lin)
print(f"ALGEBRAIC 7-row parity-forced U_lin injectivity on ALL 524,288 P: unique={len(np.unique(U_lin_all))}/524288, lift range=[{lift_lin.min()}, {lift_lin.max()}]")
print(f"Done in {time.time()-t0:.1f}s")
