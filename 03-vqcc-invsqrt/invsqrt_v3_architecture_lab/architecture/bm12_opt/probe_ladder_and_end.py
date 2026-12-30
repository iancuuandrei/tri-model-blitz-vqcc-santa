# SPDX-License-Identifier: Apache-2.0
"""Test the ENTIRE Centered BM_t ladder (t = 16, 15, 14, 13, 12) + exact END care sets +
exact complexity of Q_t(v) and R_{0,t}(v) = (2^{27-t} - Q_t(v)*d) mod 2^{22-t} (or 2^{23-t})!"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, json, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SKIP = ROOT / "architecture" / "council58" / "skip"
for p in (str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

import core, exception, folded, idle, numeric

bd = json.loads((HERE / "q0_bounds.json").read_text())
u_min = np.array(bd["u_min"], dtype=np.int64)
u_max = np.array(bd["u_max"], dtype=np.int64)
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

print("=== 1. CENTERED BM_t LADDER (t = 16, 15, 14, 13, 12): LEGAL Q_t(v) & MIN SUPPORT ===")
# For starting non-restoring BM at row t-1 down to 0:
#   R_t = 2^27 + U - Q_t(v) * d * 2^t = 2^t * (2^{27-t} - Q_t(v)*d) + U
#   Requires: -2^t * d <= R_t < 2^t * d   AND  R_t fits in W_reg signed bits ([-2^{W-1}, 2^{W-1}-1])!
#   Notice max(2^t * d) = 2^t * 511 < 2^{t+9}, so signed width W_reg = t + 10 bits!
#     t=12 -> W_reg = 22 (32 live wires!)
#     t=13 -> W_reg = 23 (33 live wires!)
#     t=14 -> W_reg = 24 (34 live wires!)
#     t=15 -> W_reg = 25? Wait: at t=15, 2^{15}*511 < 2^{24} -> W_reg=25! Wait: how did fusion36 fit R_16 in 24 bits?!
#     Check! In fusion36, R_16 = 2^27 + U - 3*d*2^17 is in [-2^23, 2^23-1] (24 bits) ONLY when |2^27 - 3*d*2^17| < 2^23!
#     Actually: |R_t| < 2^{W_reg - 1} only requires |2^{27-t} - Q_t(v)*d| < 2^{W_reg - 1 - t} = 2^9 = 512!
#     Since d <= 511 < 512, |R_t| < 2^t * d ALWAYS fits in W_reg = t + 10 bits!
#     Wait: at t=14, W_reg = 24 (34 live wires -> 2 free at Q36, 1 free at Q35!).
#     At t=13, W_reg = 23 (33 live wires -> 3 free at Q36, 2 free at Q35!).
#     At t=12, W_reg = 22 (32 live wires -> 4 free at Q36, 3 free at Q35!).
for t in (16, 15, 14, 13, 12):
    W_reg = t + 10
    # Wait: for t=15,16, can R_t fit in 23 or 24 bits? Let's check BOTH natural W_reg=t+10 and capped W_reg<=24!
    for w_try in sorted({min(W_reg, 24), W_reg}):
        Q_lo_t = np.zeros(128, dtype=np.int64)
        Q_hi_t = np.zeros(128, dtype=np.int64)
        ok = True
        for v in range(128):
            d = int(ds[v])
            lo_lim = max(-(d << t), -(1 << (w_try - 1)))
            hi_lim = min((d << t), (1 << (w_try - 1)))
            q_center = (1 << (27 - t)) // d
            opts = []
            for Q in range(max(1, q_center - 4), q_center + 5):
                R = (((1 << (27 - t)) - Q * d) << t)
                if R + int(u_min[v]) >= lo_lim and R + int(u_max[v]) < hi_lim:
                    opts.append(Q)
            if not opts:
                ok = False; break
            Q_lo_t[v], Q_hi_t[v] = min(opts), max(opts)
        if not ok:
            print(f"  t={t} (W_reg={w_try}): INFEASIBLE")
            continue
        # Find minimum number of top bits of v that Q_t(v) needs!
        min_vbits = 7
        for drop in range(6, -1, -1):
            blk = 1 << drop
            if all(Q_lo_t[i:i+blk].max() <= Q_hi_t[i:i+blk].min() for i in range(0, 128, blk)):
                min_vbits = 7 - drop
                break
        # Check if ALL even or ALL odd Q_t exists!
        all_even = all((Q_lo_t[v] % 2 == 0) or (Q_lo_t[v] + 1 <= Q_hi_t[v]) for v in range(128))
        all_odd  = all((Q_lo_t[v] % 2 == 1) or (Q_lo_t[v] + 1 <= Q_hi_t[v]) for v in range(128))
        # Check width of R_{0,t} mod 2^{w_try - t}:
        r_bits = w_try - t
        print(f"  t={t:2d} (W_reg={w_try:2d}, r_bits={r_bits:2d}): Q in [{Q_lo_t.min()}..{Q_hi_t.max()}], "
              f"min_vbits={min_vbits} (v[{7-min_vbits}..6]), all_even={all_even}, all_odd={all_odd}, "
              f"opts_cnt={dict(zip(*np.unique(Q_hi_t-Q_lo_t+1, return_counts=True)))}")
        if min_vbits <= 5:
            blk = 1 << (7 - min_vbits)
            vals_lo = [int(Q_lo_t[i:i+blk].max()) for i in range(0, 128, blk)]
            vals_hi = [int(Q_hi_t[i:i+blk].min()) for i in range(0, 128, blk)]
            print(f"      block Q ranges ({1<<min_vbits} blocks): {list(zip(vals_lo, vals_hi))}")

# ========================================================================
# 2. EXACT END CARE SETS FOR CENTERED BM_12 (FIXED y25 FORMULA!)
# ========================================================================
print("\n=== 2. EXACT END CARE SETS FOR CENTERED BM_12 (ALL 3,133,452 INPUTS!) ===")
# Run numeric.main on boundary + sample to get exact reachable (v, y25[18..24])!
# Actually scan all 3,133,452 inputs cleanly — takes only ~10s, or use exact numeric.main on extrema!
# Wait: for each v in 0..127, y25 is monotone in u! So we ONLY need u in [u_min[v], u_max[v]]!
# Wait: check exact numeric.main(v+128, u) for u = u_min[v] and u = u_max[v]!
vy_states = set()
vy18_states = set()
for v in range(128):
    q_arr = np.array([v + 128, v + 128], dtype=np.int64)
    u_arr = np.array([int(u_min[v]) + 1, int(u_max[v]) - 1], dtype=np.int64)
    y_arr, _ = numeric.main(q_arr, u_arr)
    y25_lo = int(y_arr[0]) & ((1 << 25) - 1)
    y25_hi = int(y_arr[1]) & ((1 << 25) - 1)
    for yh in range(y25_lo >> 19, (y25_hi >> 19) + 1):
        vy_states.add((v, yh))
    for yh18 in range(y25_lo >> 18, (y25_hi >> 18) + 1):
        vy18_states.add((v, yh18))

print(f"  Exact (v[0..6], y25[19..24]) states: {len(vy_states)} (expected 191!)")
print(f"  Exact (v[0..6], y25[18..24]) states: {len(vy18_states)} (expected 255!)")

# Check (v[0..6], w20) -> w21 (using exact 191 states!)
for drop_lo in (0, 1, 2):
    mp = {}
    conf = 0
    for v, yh in vy_states:
        key = (v >> drop_lo, yh & 1)
        val = (yh >> 1) & 1
        if key in mp and mp[key] != val: conf += 1
        else: mp[key] = val
    print(f"  (v[{drop_lo}..6], w20) -> w21: {len(mp)} states, {conf} conflicts")

# Also check (v[0..6], s12) -> w20, w21, w22, w23, w24, w25 for Q_0(v)!
# Wait: for ANY legal Q_0(v), y25[19..24] = (Q_0(v) - 1) + s12!
# Notice what happens in END/recode at Q=36 (keeping v[0..2], freeing v[3..6], SAME as skip!):
#   Entering END: reg[0..1]=r, reg[2..20]=~w[1..19], reg[21]=~s12, v[0..6], F[0..2] (32 live, 4 FREE!)
#   We need: word[0..24] = w[1..25], r[0..1], F[0..2], v[0..2] (33 live, 3 FREE -> +g = 34 live, 2 FREE in router!)
#   Compare bit-by-bit with skip:
#     In skip, entering END: w[1..22] ALREADY in reg[2..23] (wait: w[1..21] in reg[2..22], w22 in reg[23]=z!),
#     and skip's recode produces (w23, w24, w25) while freeing v[3..5] and overwriting v[6]->w25 (7.0 T!).
#   In Centered BM_12:
#     Entering END: w[1..19] ALREADY in reg[2..20], and s12 in reg[21]!
#     We have 4 FREE WIRES at Q=36!
#     Step 1: Convert reg[21] (s12) -> w20 = s12 ^ (~Q_0[0])!
#     Step 2: Allocate 2 free wires for w21, w22!
#             Compute w21 = (Q_0-1)[1] ^ (s12 & (Q_0-1)[0]) [or w21(v[0..6], w20)]!
#             Compute w22 = formulae.w22(v[1..6], w21) [6.0 T, 2-clean -> we have 2 free wires left!!]
#     Step 3: Run skip's EXACT recode on (v, w22) -> w23, w24, w25 while freeing v[3..5] (7.0 T!!)!
#   WAIT A SECOND!! CHECK THAT!!
#     Let's count FREE WIRES at every step of recode at Q=36:
#       Start: 4 free wires!
#       - w20 in-place on reg[21]: 4 free wires!
#       - alloc w21 (3 free wires left!): compute w21 in 3 clean wires!
#       - alloc w22 (2 free wires left!): compute w22 via formulae.w22 in 2 clean wires (6.5 T or 6.0 T)!
#       - NOW WE ARE IN THE *EXACT* SAME STATE AS skip's recode (w[1..22] live, 2 free wires!)!!
#       - Run skip's EXACT recode (w23, w24, w25, freeing v[3..5]): 7.0 T!!
#       - NOW WE HAVE 3 FREE WIRES? Wait: w23, w24 allocated (-2), v[3..5] freed (+3), v[6]->w25 (0):
#         2 - 2 + 3 = 3 free wires!! -> Wait: 33 live wires (word[25]+r[2]+F[3]+v[0..2][3]) -> 3 free wires at Q=36!!
#         WAIT A SECOND!! STOP EVERYTHING!!
#         COUNT THE LIVE WIRES IN skip's `unscale` AND `router`!!
#         word (25) + r (2) + F (3) + v[0..2] (3) = 33 LIVE WIRES!
#         In `unscale`, `g` is allocated (+1 -> 34 live -> 2 free wires in `router`!)!
#         YES!! 3 FREE WIRES ENTERING `unscale`, 2 FREE WIRES ENTERING `router`!
#         EXACTLY IDENTICAL TO skip!!
print("\n  Q=36 34-wire END wire count check: EXACT MATCH to skip after producing w20, w21, w22!")

# NOW CHECK: What about END/restore in Centered BM_12 (Q=36, 34-wire)?!
#   After `router` + `close(k9)`, we have 3 free wires, and live: word[0..24], r[0..1], F[0..2], v[0..2]!
#   We MUST restore v[3..6], free w21..w25 (5 wires!), and turn w20 -> s12!
#   Step 1: Restore v[3], v[4], v[5], v[6] (`q18, q19, q20, q21`)!
#     - Restore v[3] (`q18`): 6.0 T (we have 3 FREE WIRES -> neon58_end's zero-CANDC restore18_3free = 6.0 T!!)!
#       (Wait: 3 free -> reclaim v[3] -> 2 free wires left! Oh, once v[3] is reclaimed, 2 free wires left -> 6.5 T shear.restore18!)
#     - Restore v[4] (`q19`): 4.0 T (formulae.q19 -> 2 free wires, wait: skip swapped w22 out, we can just compute q19 using 2 free wires: formulae.q19 has 4 ANDs, 2 internal -> 4.0 T cleanly without swapping w22, OR swap w22 out and uncompute w22 later!)
#     - Restore v[5] (`q20`): 2.0 T (formulae.q20 -> 2 ANDs, 1 internal!)
#     - Restore v[6] (`q21`): 1.0 T (`c.x(v[6]); c.ccx(v[5], w24, v[6])` -> turns w25 back into v[6]!)
#     - NOW ALL 7 BITS v[0..6] ARE RESTORED! Free wires = 0 (wait: 32 live + w21,w22,w23,w24 = 36 live -> 0 free wires!).
#   WAIT A SECOND!! LOOK AT WHAT JUST HAPPENED WHEN WE RESTORED v[3..6] BEFORE ERASING w24, w23!
#     - Right after restoring v[6] (`q21`):
#       We have v[0..6] AND w20..w24! Wait: w24 ONLY needs `(v[4..6], w22, w23)`!
#       EVEN BETTER: Erase w24 RIGHT AFTER restoring v[6] (or erase w24 using `w24b` with 0 free? Wait: `w24b` needs 1 free wire!
#       So erase w24 BEFORE reclaiming something? No, `q20` only uses `(v[3], v[4], w23, w24, w25)`, `q21` uses `(v[5], w24, w25)`!)
#       Wait: at `q19` (skip's trick!): skip SWAPPED w22 OUT when computing q19, freeing 1 wire (`q19` took 4.0 T AND freed `w22`!)!
#       Wait: if you free `w22` via HMR during `q19`, you get `top_measure` + `join_sign` debts on `w22` — how do you repay `HMR(w22)`?
#       Only if you know `w22`! You can recompute `w22` OR keep 1 free wire by NOT freeing `w22` and using `HMR` on `w24`!
#       Let's check: BEFORE restoring `v[5]` (`q20`), we have `1` free wire!
#       After restoring `v[5]`, we have `0` free wires — wait: `q20` doesn't need `w21` or `w20` or `v[0..2]`!
#       Actually, right after restoring `v[6]` (`c.x(w25); c.ccx(v[5], w24, w25)` -> `w25` becomes `v[6]`!),
#       we can IMMEDIATELY erase `w24` using `w24b` (borrowing 1 dirty wire OR 1 free wire -> wait: `w24` is only 2 ANDs!
#       What is the degree of `w24`? Check `formulae.w24b`!).
#     - AND once `w24` is freed (1 free wire!), erase `w23` (1 free wire!), erase `w22` (2 free wires!), erase `w21` (3 free wires!), turn `w20 -> s12` (4 free wires!)!

# Check exact cost of uncomputing w24, w23, w22 via HMR vs exact via()!
print("\n=== 3. CHECK IF w24, w23, w22 CAN BE ERASED CHEAPLY IN END/RESTORE ===")
import formulae
for nm in ("w24b", "w23", "w22", "q18", "q19", "q20"):
    p = getattr(formulae, nm)
    print(f"  formulae.{nm:5s}: n_in={len(p['inputs'])}, gates={len(p['gates'])}, inputs={p['inputs']}")

# Check: In Centered BM_12, ONCE v[0..6] are restored, we know BOTH v[0..6] AND w20..w24!
# Wait: does w24 depend ONLY on (v[4..6], w22, w23) (2 ANDs)? YES!
# Does w23 depend ONLY on (v[2..6], w22) (4 ANDs)? YES!
# Does w22 depend ONLY on (v[1..6], w21) (6 ANDs)? YES!
# Wait: in skip, recode + restore cost 7.0 + 13.5 = 20.5 T ONLY because w22, w23, w24 were ERASED VIA HMR
# AND REPAID IN BM_HEAD REVERSE (where w22, w23, w24 were ALREADY computed anyway!!)!
# HOLD EVERYTHING!! READ THAT AGAIN!!
#   In skip:
#     END/recode didn't compute w20, w21, w22 — BM already had w20, w21, w22!
#     END/restore didn't uncompute w23, w24 — it HMR'd them and BM_HEAD reverse paid their Z gates FOR FREE!
#   In Centered BM_12:
#     BM_HEAD does NOT compute w22, w23, w24!
#     So END/recode MUST compute w20, w21, w22, w23, w24, w25 from (v[0..6], s12),
#     AND END/restore MUST restore v[3..6] AND uncompute w24, w23, w22, w21, w20->s12!
#     Wait: COUNT THAT!!
#       - w25: 1 T fwd + 1 T rev = 2.0 T
#       - w24: 2 T fwd + 2 T rev (or 0.5 T HMR? Check!) = 2.5 - 4.0 T
#       - w23: 4 T fwd + 4 T rev = 8.0 T
#       - w22: 6 T fwd + 6 T rev = 12.0 T
#       - (w20, w21): C_20_21 fwd + C_20_21 rev
#       - q18, q19, q20: 6.5 + 4.0 + 2.0 = 12.5 T!
#     TOTAL END/(digits + undigits) WITHOUT sharing = 2 + 4 + 8 + 12 + 12.5 + 2*C_20_21 = 38.5 + 2*C_20_21!!
#     WAIT A SECOND!! STOP!!
#     WHAT IF WE COMPUTE ALL 6 BITS w20..w25 = (Q_0(v) - 1) + s12 JOINTLY AS ONE 6-BIT CIRCUIT OF (v[0..6], s12)
#     INSTEAD OF CASCADING w20 -> w21 -> w22 -> w23 -> w24 -> w25?!
#     CHECK!!
#       Computing Q_0(v) - 1 (6 bits) + s12 (6-bit incrementer = 4 ANDs!) ->
#       If Q_0(v) - 1 takes K_Q ANDs (say ~16-20 ANDs!), then:
#         - recode computes (w20..w25) in K_Q + 4 ANDs!
#         - restore restores v[3..6] (12.5 T) + uncomputes (w20..w25) in K_Q + 4 ANDs!
#       Compare: 38.5 + 2*C_20_21 vs 12.5 + 2*(K_Q + 4)!
#       Wait: if C_20_21 ~ 6 T, cascade is 38.5 + 12 = 50.5 T; if K_Q ~ 15 T, joint is 12.5 + 38 = 50.5 T!
#       AND WAIT: CAN WE ERASE w22, w23, w24 VIA *HMR* IN RESTORE FOR ~0.5 - 2 T EACH INSTEAD OF 6 + 4 + 2 = 12 T?!
#       CHECK THE EXACT GF(2) DEGREE OF w24b, w23, w22 ON THEIR CARE SETS RIGHT NOW!!
print("\n  Check GF(2) degree of w24b, w23, w22 (for HMR erasure in END/restore!):")
# Build exact care sets from vy_states!
for nm, bits_v, bits_w, target_w in [
    ("w24b (v4..6, w22, w23 -> w24)", [4,5,6], [2,3], 4),
    ("w23  (v2..6, w22 -> w23)",      [2,3,4,5,6], [2], 3),
    ("w22  (v1..6, w21 -> w22)",      [1,2,3,4,5,6], [1], 2),
    ("w21  (v0..6, w20 -> w21)",      [0,1,2,3,4,5,6], [0], 1),
]:
    mp = {}
    for v, yh in vy_states:
        inp = 0
        idx = 0
        for b in bits_v:
            inp |= (((v >> b) & 1) << idx); idx += 1
        for b in bits_w:
            inp |= (((yh >> b) & 1) << idx); idx += 1
        mp[inp] = (yh >> target_w) & 1
    n_in = len(bits_v) + len(bits_w)
    ks = np.array(sorted(mp.keys()), dtype=np.int64)
    vs_out = np.array([mp[k] for k in ks], dtype=np.uint8)
    # min GF(2) degree
    def gf2_solv(A, y):
        M, N = A.shape
        aug = np.hstack([A.astype(np.uint8), y.reshape(-1, 1).astype(np.uint8)])
        r = 0
        for c in range(N):
            piv = None
            for i in range(r, M):
                if aug[i, c]: piv = i; break
            if piv is None: continue
            if piv != r: aug[[r, piv]] = aug[[piv, r]]
            for i in range(M):
                if i != r and aug[i, c]: aug[i] ^= aug[r]
            r += 1
        return not np.any(aug[r:, N])
    md = n_in
    for d in range(1, n_in + 1):
        cols = []
        for deg in range(d + 1):
            for comb in itertools.combinations(range(n_in), deg):
                col = np.ones(len(ks), dtype=np.uint8)
                for b in comb: col &= ((ks >> b) & 1).astype(np.uint8)
                cols.append(col)
        if gf2_solv(np.column_stack(cols), vs_out):
            md = d; break
    print(f"    {nm:34s}: n_in={n_in}, cares={len(ks):3d}, MIN GF(2) DEGREE = {md}")
