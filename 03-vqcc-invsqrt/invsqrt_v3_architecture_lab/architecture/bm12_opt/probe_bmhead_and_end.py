# SPDX-License-Identifier: Apache-2.0
"""Phase 1 deep analysis:
  1) Exact legal Q_0(v) in [Q_lo, Q_hi] (saved to q0_bounds.json for instant reuse).
  2) Exact cost & structure of:
     (a) Direct R_0(v) = (32768 - Q_0(v)*d) mod 1024 Boolean / matrix-rank / shared-product synthesis.
     (b) Algebraic Q_0(v) = Q_base(v) + delta(v) (1-seg, 2-seg, 4-seg, 8-seg) + exact cost of
         reg[12..21] += R_0(v).
     (c) Signed-row Head22-M2 + exact cost of Q_0(v) bit-by-bit synthesis (using Q_lo..Q_hi freedom!).
  3) Exact END recode & restore structure for Centered BM_12 at Q=36 (34-wire & 33-wire) and Q=35 (33-wire)!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, json, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SKIP = ROOT / "architecture" / "council58" / "skip"
for p in (str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

import exception, folded, idle, numeric, core

N = 3133452
h_cor = folded.correction()
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

bounds_file = HERE / "q0_bounds.json"
if bounds_file.exists():
    bd = json.loads(bounds_file.read_text())
    u_min = np.array(bd["u_min"], dtype=np.int64)
    u_max = np.array(bd["u_max"], dtype=np.int64)
    Q_lo = np.array(bd["Q_lo"], dtype=np.int64)
    Q_hi = np.array(bd["Q_hi"], dtype=np.int64)
else:
    u_min = np.full(128, 10**9, dtype=np.int64)
    u_max = np.full(128, -10**9, dtype=np.int64)
    for s in range(1, N + 1, 262144):
        xs = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
        k, q, P, _, _ = exception.adjust_pre_div2(xs)
        u = 2 * P + h_cor[(P >> 7) + 2048]
        v = q - 128
        np.minimum.at(u_min, v, u - 1)
        np.maximum.at(u_max, v, u + 1)
    Q_lo = np.zeros(128, dtype=np.int64)
    Q_hi = np.zeros(128, dtype=np.int64)
    for v in range(128):
        d = int(ds[v])
        lo_lim = max(-4096 * d, -(1 << 21))
        hi_lim = min(4096 * d, (1 << 21))
        opts = [Q for Q in range(60, 132)
                if 4096 * (32768 - Q * d) + int(u_min[v]) >= lo_lim
                and 4096 * (32768 - Q * d) + int(u_max[v]) < hi_lim]
        Q_lo[v], Q_hi[v] = min(opts), max(opts)
    bounds_file.write_text(json.dumps({
        "u_min": u_min.tolist(), "u_max": u_max.tolist(),
        "Q_lo": Q_lo.tolist(), "Q_hi": Q_hi.tolist(),
    }, indent=2) + "\n")

Q_lo_6 = np.maximum(Q_lo, 64)
Q_hi_6 = np.minimum(Q_hi, 127)
# Also note: at v=0, Q=128 works too (since u_max(0)=524286 < 524288 -> R12 < 0 -> s12=0 -> y_hi=127!)
Q_hi_ext = Q_hi.copy()  # Q_hi[0] == 128!

print("=== 1. EXACT UNCLIPPED 2-SEG & 4-SEG LINEAR APPROXIMATION OF Q_0(v) ===")
for nseg in (1, 2, 4):
    w = 128 // nseg
    for sh in (0, 1, 2, 3):
        spans = []
        for seg in range(nseg):
            sub_v = np.arange(w)
            lo_s = Q_lo_6[seg*w:(seg+1)*w]
            hi_s = Q_hi_ext[seg*w:(seg+1)*w]
            best = (999, None)
            for b in range(0, (1 << (sh + 1)) + 1):
                # exact optimal intercept a minimizing max(lo_s - qa) - min(hi_s - qa)
                for a in range(60 << sh, 135 << sh):
                    qa = (a - b * sub_v) >> sh
                    eps = np.where(0 < lo_s - qa, lo_s - qa, np.where(0 > hi_s - qa, hi_s - qa, 0))
                    sp = int(eps.max() - eps.min())
                    if sp < best[0]:
                        best = (sp, (a, b, int(eps.min()), int(eps.max())))
            spans.append(best)
        print(f"  nseg={nseg}, sh={sh}: max_span={max(s[0] for s in spans)}, per-seg={[(s[0], s[1]) for s in spans]}")

print("\n=== 2. EXACT PIECEWISE-LINEAR WITHOUT ROUNDING (Q_0 = A[seg] - B[seg]*(vl>>k) + eps) ===")
# Check Q_base(v) = A[seg] - B[seg] * (vl >> k) where B[seg] in {0, 1, 2, 3, 4} (so ZERO floor-rounding of B*vl!)
for nseg in (2, 4, 8):
    w = 128 // nseg
    for k_sh in (0, 1, 2):
        spans = []
        for seg in range(nseg):
            sub_v = np.arange(w) >> k_sh
            lo_s = Q_lo_6[seg*w:(seg+1)*w]
            hi_s = Q_hi_ext[seg*w:(seg+1)*w]
            best = (999, None)
            for b in range(0, 5):
                # find a minimizing span of eps = Q - (a - b*sub_v)
                lo_diff = lo_s + b * sub_v
                hi_diff = hi_s + b * sub_v
                # we want [lo_diff[i] - a, hi_diff[i] - a] to cover some small range [e_min, e_max]
                # equivalent to choosing a = min(hi_diff) -> e_min = 0, e_max = max(0, max(lo_diff - a))
                # Actually optimal a minimizes max(0, max(lo_diff) - a) + max(0, a - min(hi_diff))!
                a = int(hi_diff.min())
                eps = np.maximum(0, lo_diff - a)
                sp = int(eps.max())
                if sp < best[0]:
                    best = (sp, (a, b, int(eps.min()), int(eps.max())))
            spans.append(best)
        print(f"  NO-FLOOR nseg={nseg}, vl>>{k_sh}: max_eps={max(s[0] for s in spans)}, segs={[(s[0], s[1][0], s[1][1]) for s in spans]}")

print("\n=== 3. CHECK SINGLE QUADRATIC APPROXIMATION OF Q_0(v) (ZERO BRANCHES!) ===")
# Check Q_base(v) = A - (B*v >> sh1) + (C*v^2 >> sh2)
best_q = (999, None)
for B_num, sh1 in [(1, 0), (3, 2), (7, 3), (13, 4), (15, 4), (5, 3)]:
    for C_num, sh2 in [(1, 8), (1, 9), (3, 10), (5, 11), (1, 7), (3, 9), (5, 10)]:
        base = -((B_num * vs) >> sh1) + ((C_num * vs * vs) >> sh2)
        lo_d = Q_lo_6 - base
        hi_d = Q_hi_ext - base
        a = int(hi_d.min())
        eps = np.maximum(0, lo_d - a)
        sp = int(eps.max())
        if sp < best_q[0]:
            best_q = (sp, (a, B_num, sh1, C_num, sh2, int(eps.max())))
print(f"  Best global quadratic Q_0: max_eps={best_q[0]}, params={best_q[1]}")

print("\n=== 4. CHECK EXACT COMPLEXITY OF Q_0(v)[0..5] WITH DON'T-CARE OPTIMIZATION ===")
# For each bit b of Q_0(v) in [64..127] (b=0..5), check which v are forced 0, forced 1, or don't-care!
for b in range(6):
    # bit b is forced 0 iff all Q in [Q_lo_6[v], Q_hi_6[v]] have bit b == 0
    f0 = f1 = dc = 0
    for v in range(128):
        vals = {((Q >> b) & 1) for Q in range(int(Q_lo_6[v]), int(Q_hi_6[v]) + 1)}
        if vals == {0}: f0 += 1
        elif vals == {1}: f1 += 1
        else: dc += 1
    print(f"  Q_0[{b}]: forced_0={f0:3d}, forced_1={f1:3d}, dont_care={dc:3d}")

# Check exact transitions (monotone step count) of Q_0[5], Q_0[4], Q_0[3], Q_0[2], Q_0[1], Q_0[0]!
# Wait: since Q_0(v) is DECREASING in v, Q_0[5] has 1 transition, Q_0[4] has 2 transitions, Q_0[3] has 4, etc.!
# Pick Q_0(v) to put transitions at POWER-OF-TWO / SIMPLE BIT BOUNDARIES!
print("\n  Check transition windows for Q_0[5..2] (can we align transitions to clean binary thresholds?):")
for thresh in [96, 112, 80, 120, 104, 88, 72]:
    # find v range where Q_0(v) can cross from >= thresh to < thresh
    last_ge = max(v for v in range(128) if Q_hi_6[v] >= thresh)
    first_lt = min(v for v in range(128) if Q_lo_6[v] < thresh)
    print(f"    Q_0 >= {thresh:3d} boundary: v_cut in [{first_lt - 1:3d}, {last_ge:3d}] (binary: {bin(first_lt-1)} .. {bin(last_ge)})")

print("\n=== 5. CHECK GF(2) MATRIX RANK OF R_0(v)[0..9] UNDER 4+3 SPLIT (16x8) AND 3+4 SPLIT (8x16) ===")
# Using canonical Q_mid
Q_mid = np.clip(np.round(32768.0 / ds).astype(np.int64), Q_lo_6, Q_hi_6)
R0_mid = (32768 - Q_mid * ds) & 1023

def gf2_rank(M):
    A = M.copy().astype(np.uint8)
    r = 0
    rows, cols = A.shape
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i; break
        if piv is None: continue
        if piv != r: A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r

print("  Per-bit GF(2) rank of R0_mid[b] as 16x8 (v[3..6] x v[0..2]) and 8x16 (v[4..6] x v[0..3]):")
for b in range(10):
    bits = ((R0_mid >> b) & 1).astype(np.uint8)
    r16 = gf2_rank(bits.reshape(16, 8))
    r8  = gf2_rank(bits.reshape(8, 16))
    print(f"    R_0[{b}]: rank(16x8)={r16}, rank(8x16)={r8}")

print("\n=== 6. CHECK EXACT NW.plan COSTS FOR 10-BIT ADDER AND BM_HEAD ROWS ===")
NW = core.NW
for L in range(1, 10):
    costs = {}
    for C in (2, 3, 4, 5, 6):
        p = NW.plan(L, C)
        costs[C] = p[1] if p[0] is not None else None
    print(f"  NW.plan(L={L}, C=2..6): {costs}")

print("\n=== 7. CHECK END RECODE / RESTORE MINIMUM DEPENDENCY FOR CENTERED BM_12 ===")
# For Centered BM_12:
#   After BM12 + BM_TAIL:
#     reg[0..1]   = r (2 bits)
#     reg[2..20]  = ~y25[0..18] (19 bits)
#     reg[21]     = ~s12 (1 bit)
#     v[0..6]     = v (7 bits)
#     F[0..2]     = F (3 bits)
#   Total live = 32 wires!
#   At Q=36: 4 free wires entering END!
#   At Q=35: 3 free wires entering END!
#   We need word = y25[0..24] (25 bits = 19 bits from reg[2..20] + 6 new bits y25[19..24]!)
#   Wait: y25[19..24] = (Q_0(v) - 1) + s12!
#   Notice reg[21] ALREADY holds s12 (1 bit!) -> we can convert reg[21] IN-PLACE to y25[19] (w20)!!
#   Because y25[19] = (Q_0(v) - 1)[0] ^ s12 = (~Q_0(v)[0]) ^ s12!!
#   WAIT A SECOND!! CHECK THAT!!
#   If we convert reg[21] -> w20 = s12 ^ (~Q_0(v)[0]) IN-PLACE:
#     Then we only need 5 MORE wires for w21, w22, w23, w24, w25!!
#     AND look at the wire budget for 34-wire END (at Q=36, C=2 router) vs 33-wire END (at Q=36 C=3 router / Q=35 C=2 router):
#       - Live entering END: 32 wires (reg[0..21] + v[0..6] + F[0..2])
#       - Need 5 more word wires (w21..w25): 32 + 5 = 37 wires!
#       - Freeing v[3..6] (4 bits -> keep v[0..2], SAME as skip!): 37 - 4 = 33 live? WAIT A SECOND!!
#       - COUNT AGAIN!!
#         word[0..24] (25) + r[0..1] (2) + F[0..2] (3) + v_kept (k) = 30 + k live wires!
#         - Keep v[0..2] (k=3, SAME as skip!): 33 live wires!! WAIT: why was skip 34 live?!
#           Because skip kept v[6] (`M[0]`) as `w25` (`word[24]`)! Wait: in skip:
#           word[0..24] (25) + r[0..1] (2) + F[0..2] (3) + v[0..2] (3) = 33 live wires!!
#           PLUS `g` inside unscale/router = 34 live wires -> leaving 2 free wires at Q=36!!
#         - Keep v[0..1] (k=2, drop v[2]): 32 live wires (33 with `g`) ->
#           - At Q=36: **3 FREE WIRES IN ROUTER (`-5.0 T` continuous eq(r) carry -> 96.5 T!!)**
#           - At Q=35: **2 FREE WIRES IN ROUTER (101.5 T unmodified router!!)**
print("  Live wire count in END:")
print("    Keep v[0..2] (k=3): 25(word) + 2(r) + 3(F) + 3(v0..2) = 33 live (+g = 34 -> C=2 at Q36, C=1 at Q35)")
print("    Keep v[0..1] (k=2): 25(word) + 2(r) + 3(F) + 2(v0..1) = 32 live (+g = 33 -> C=3 at Q36, C=2 at Q35!)")
print("    Keep v[0]    (k=1): 25(word) + 2(r) + 3(F) + 1(v0)    = 31 live (+g = 32 -> C=4 at Q36, C=3 at Q35!)")

# Check exact relation between (v[0..6], s12) and y25[19..24] = (Q_0(v) - 1) + s12!
# WAIT A SECOND!!
# Notice:
#   y25[19..24] = (Q_0(v) - 1) + s12 = Q_0(v) - (1 - s12)!!
#   AND in BM12 + BM_TAIL, reg[21] ALREADY stores (1 - s12) (because reg[2..21] are COMPLEMENTED!!)!
#   WAIT:
#     If s12 == 1 (reg[21] == 0): y25[19..24] == Q_0(v)!!
#     If s12 == 0 (reg[21] == 1): y25[19..24] == Q_0(v) - 1!!
#   Wait: what if we pick Q_0(v) to ALSO make y25[19..24] ultra-cheap to compute AND v[3..6] (or v[2..6]) ultra-cheap to restore?!
#   Wait: v[3..6] restoration ONLY depends on y25[19..24] and v[0..2] — WHICH IS COMPLETELY INDEPENDENT OF Q_0(v)!!
#   STOP AND VERIFY THAT!!
#   y25 IS THE EXACT QUOTIENT FLOOR((2^27 + U) / d) — IT DOES NOT DEPEND ON Q_0(v) AT ALL!!
#   SO:
#     - v[3..6] (q18, q19, q20, q21) restoration from (y25[19..24], v[0..2]) IS 100% IDENTICAL TO fusion36 / skip!!
#       (13.5 T at C=2, 13.0 T at C=3!!)
#     - AND v[2] (q17) restoration from (y25[18..24], v[0..1]) IS 100% IDENTICAL TO neon58_end / o35_wide!
#     - ONLY s12 = (y25[19] ^ Q_0(v)[0] ^ 1) depends on Q_0(v), AND IT ONLY DEPENDS ON BIT 0 OF Q_0(v)!!
print("\n  CRITICAL STRUCTURAL THEOREM:")
print("    1) y25[0..24] is INVARIANT under the choice of Q_0(v)!")
print("    2) Therefore restoring v[3..6] (q18..q21) uses skip's EXACT 13.0/13.5 T circuits!")
print("    3) Restoring s12 = y25[19] ^ Q_0(v)[0] ^ 1 ONLY needs Q_0(v)[0] (1 bit!),")
print("       Wait: ONCE v[0..6] is restored, we ALREADY HAVE v[0..6] to uncompute y25[19..24] -> s12?!")
print("       HOLD ON! Think! In END/restore, we restore v[3..6] FIRST, then we have ALL of v[0..6]!")
print("       Once we have v[0..6], we just need to erase w21..w25 (5 wires!) and turn w20 -> ~s12!")
print("       WAIT A SECOND!! ERASING w21..w25 VIA HMR?! NO — w21..w25 WERE COMPUTED FROM (v, s12)!")
print("       If recode computes w20..w25 cleanly from (v, s12), what is the EXACT cost of recode + restore?!")
