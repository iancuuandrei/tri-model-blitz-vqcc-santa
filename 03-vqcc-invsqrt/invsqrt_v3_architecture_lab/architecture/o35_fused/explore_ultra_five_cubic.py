# SPDX-License-Identifier: Apache-2.0
"""Systematically find the LOWEST TOTAL-TOFFOLI (rows + ANDs + phase!) cubic architecture for Q35 FIVE:
  1. Exact zero-AND-offset (2*k*W = W - (W^k) + (2^w-1)*k) 1-row, 2-row, 3-row cubics on m1..m7!
  2. Top-down don't-care bit-by-bit synthesis (b5..b0) targeting K <= 10 ANDs TOTAL!
  3. Exact minimum-AND shared DAG for on-disk o35_curve 4q_2and_nocap62 & 4q_2and_orig_cap60!"""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CURVE = HERE.parent / "o35_curve"
sys.path.insert(0, str(CURVE))
from screen_v2 import z_bits

# Exact legal target mag_lo, mag_hi on all 128 bins m1..m7:
t_g = np.arange(-8192, 8192, dtype=np.int64)
tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
leg = (t_g >= -8129) & (t_g <= 8128)
c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))
Zg = z_bits(t_g, 14)
z1 = Zg[1]; sgn = 1 - 2 * z1
m_arr = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 9)]
M_bin = sum(m_arr[k] << (7 - k) for k in range(1, 8))

mag_lo = np.zeros(128); mag_hi = np.zeros(128); mag_mid = np.zeros(128)
for mv in range(128):
    mk = leg & (M_bin == mv)
    vals = sgn[mk] * c34_ex[mk]
    mag_lo[mv] = vals.min(); mag_hi[mv] = vals.max()
    mag_mid[mv] = 0.5 * (vals.min() + vals.max())

# Note: also check exact (1<<27)*(tf**3) vs (1<<27)*(tf**3/(1-tf))!
# WAIT A SECOND!! c3 is symmetric sgn*mag, while c4 = tf^4/(1-tf) is EVEN in t!
# In sq_ref + c3, sq_ref ALREADY approximates t^2 + t^4? Check!
# Wait: let's check what 4q_2and_nocap62 approximates!
bm = json.loads((CURVE / "j61_backend_masks.json").read_text())
idx = np.arange(128, dtype=np.int64)
m1 = (idx >> 6) & 1; m2 = (idx >> 5) & 1; m3 = (idx >> 4) & 1
m4 = (idx >> 3) & 1; m5 = (idx >> 2) & 1; m6 = (idx >> 1) & 1; m7 = idx & 1
q = 2 * m1 + m2; p34 = m3 & m4; p35 = m3 & m5
feats = {"1": np.ones_like(m1), "m3": m3, "m4": m4, "m5": m5, "m6": m6, "m7": m7, "p34": p34, "p35": p35}
spec = bm["j61_L6_h3_i7_4q2and_nocap"]["curve_meta"]["cubic_spec"]
mag_4q = np.zeros(128, dtype=np.int64)
for qi in range(4):
    val = np.zeros(128, dtype=np.int64)
    for fk, coef in spec["quarters"][str(qi)].items():
        if coef: val += int(coef) * feats[fk]
    mag_4q = np.where(q == qi, val, mag_4q)

# Target is 64 * u^3 (since sgn*64*u^3 = 64*t^3)! Check error of mag_4q vs 64*u^3 AND vs c34_ex!
u128 = (2.0 * idx + 1.0) / 256.0
tgt64 = 64.0 * (u128 ** 3)
print(f"4q_2and_nocap62 vs 64*u^3: max_abs={np.max(np.abs(mag_4q - tgt64)):.3f}, span={(mag_4q-tgt64).max()-(mag_4q-tgt64).min():.3f}")
# Compute exact span of (sq_ref + sgn*mag - exact_1_over_sqrt) on legal T!
from explore_sweet_spots import folded_square_partial_h
sq_ref, _, _, _ = folded_square_partial_h(Zg, 14, 15, 3, max_i=7)
# Ideal f_ex(t) = (1<<27)*(2/sqrt(1+tf) - 2 + tf) ... wait: let's check exact residual of sq_ref + sgn*mag_4q!
# Actually ideal f(t) = (1<<27)*(t^2 + t^3 + ...)? Wait: 1/sqrt(1-x) -> u = 2p + f(t), let's compute ideal f_ex from t^2/(1-t)!
f_ideal = (1 << 27) * (tf ** 2 / (1.0 - tf))  # wait: check against sq_ref + sgn*mag_4q!
diff4q = (sq_ref + sgn * mag_4q[M_bin])[leg] - f_ideal[leg]
print(f"4q_2and_nocap62 residual vs (1<<27)*t^2/(1-t): [{diff4q.min():.2f}, {diff4q.max():.2f}], span={diff4q.max()-diff4q.min():.2f}")

# Even better: compute exact per-bin target `tgt_bin[m]` from `f_ideal - sq_ref` (symmetric part)!
# Since sq_ref(T) is symmetric in T, `f_ideal - sq_ref` has odd part = `sgn * c3_ideal` and even part = `c4_ideal`!
# For any candidate `mag[0..127]`, exact U-residual span on legal T is:
def eval_span_L6h3(mag_arr):
    c3 = sgn * mag_arr[M_bin]
    r = (sq_ref + c3)[leg] - f_ideal[leg]
    return float(r.max() - r.min()), float(np.max(np.abs(mag_arr - tgt64)))

print("Baseline 4q_2and_nocap62 span(L6h3), max_vs_64u3:", eval_span_L6h3(mag_4q))

# =============================================================================
# PART 1: ZERO-AND-OFFSET CUBICS!
# Recall: for ANY bit k_i (function of m1,m2,m3) and ANY linear subword W_i of m3..m7:
#   -(1-2s) * (2 * k_i * W_i) = (W_i ^ k_i ^ s) + (W_i ^ ~s) + fn(s, k_i)!
# WAIT A SECOND!! Look at adding ONLY TWO OR THREE SUCH TERMS!
# In U-units:
#   Suppose mag(m) = B(m1,m2,m3) + c_A * k_A(m1,m2,m3) * R_A + c_B * k_B(m1,m2,m3) * R_B
#   where B(m1,m2,m3) is a 6-bit function of ONLY 3 BITS (m1, m2, m3) -> ONLY 4 ANDs TOTAL!!
#   AND k_A, k_B are functions of ONLY (m1, m2, m3) -> **0 EXTRA ANDs** (reuse the SAME 4 ANDs!!)!
#   AND R_A, R_B are raw mantissa words (e.g. R4 = 8*m4+4*m5+2*m6+m7, or R3 = 4*m4+2*m5+m6)!
# CHECK WHAT HAPPENS WITH ONLY 2 TERMS `k_A * R4` AND `k_B * (R4 >> 1)` (OR `k_A * 2*R4 + k_B * R4`):
#   Total ANDs for B + k_A + k_B = ONLY **4 ANDs** (`8.00 T` TOTAL)!!
#   Wait: how many extra adder rows?!
#   - `B(m1,m2,m3)` (1 row)
#   - `k_A * R`: uses `(R ^ k_A ^ s)` + `(R ^ ~s)`!
#   - `k_B * R`: uses `(R ^ k_B ^ s)` + `(R ^ ~s)`!
#   HOLD ON!! `(R ^ ~s)` ONLY NEEDS TO BE ADDED ONCE (with weight `c_A + c_B`)!
#   WAIT A SECOND!! WHAT IF WE USE `k_A = m1` (0 ANDs!) AND `k_B = m1 & m2` (1 AND!) AND `k_C = ...`?!
#   Let's measure the EXACT span of ALL 1-slope, 2-slope, and 3-slope `(m1,m2,m3)` piecewise-linear cubics!
# =============================================================================
print("\n=== PART 1: EXACT PIECEWISE-LINEAR OVER 8 OCTANTS H=(m1,m2,m3) WITH R=(m4,m5,m6,m7) ===")
H3 = 4 * m1 + 2 * m2 + m3
R4 = 8 * m4 + 4 * m5 + 2 * m6 + m7
R3 = 4 * m4 + 2 * m5 + m6
R2 = 2 * m4 + m5

# For any allowed set of slopes `slopes` (in units of R4/16, i.e., multiplier of R4, or integer coeff of R4, R3, R2):
# Note: R4 = 16*f, R3 = floor(8*f), R2 = floor(4*f), m4 = floor(2*f)!
# Look at subsets of {R4, R3, R2, m4} (4 binary choices per octant H -> 16 possible slopes!):
# Each slope choice `s_H = (a4, a3, a2, a1) in {0,1}^4` means:
#   term_H = a4*R4 + a3*R3 + a2*R2 + a1*m4!
#Wait: for EACH H = 0..7, find the optimal (base_H, a4, a3, a2, a1) minimizing max|base + term - tgt64|!
for label, allowed_terms in [
    ("ONLY {R4, R3} (2 slopes!)",           [(a4, a3, 0, 0) for a4 in (0,1) for a3 in (0,1)]),
    ("ONLY {R4, R2} (2 slopes!)",           [(a4, 0, a2, 0) for a4 in (0,1) for a2 in (0,1)]),
    ("ONLY {R4, R3, R2} (3 slopes!)",       [(a4, a3, a2, 0) for a4 in (0,1) for a3 in (0,1) for a2 in (0,1)]),
    ("ONLY {R4, R3, R2, m4} (4 slopes!)",   [(a4, a3, a2, a1) for a4 in (0,1) for a3 in (0,1) for a2 in (0,1) for a1 in (0,1)]),
    ("ONLY {R4 + 2*R2, R4, R3, R2}",        [(0,0,0,0),(0,0,1,0),(0,1,0,0),(0,1,1,0),(1,0,0,0),(1,0,1,0),(1,1,0,0)]),
]:
    mag_best = np.zeros(128, dtype=np.int64)
    chosen = []
    for h in range(8):
        sl = slice(16 * h, 16 * h + 16)
        best = (1e9, 0, None, None)
        for tup in allowed_terms:
            a4, a3, a2, a1 = tup
            trm = a4 * R4[sl] + a3 * R3[sl] + a2 * R2[sl] + a1 * m4[sl]
            # optimal integer base:
            diff = tgt64[sl] - trm
            b_opt = int(np.rint(0.5 * (diff.min() + diff.max())))
            if h == 0: b_opt = 0
            # also cap at 62 on h=7:
            for b in range(max(0, b_opt - 2), b_opt + 3):
                val = b + trm
                if val.max() > 62: continue
                err = float(np.max(np.abs(val - tgt64[sl])))
                if err < best[0]:
                    best = (err, b, tup, val.copy())
        mag_best[sl] = best[3]
        chosen.append((h, best[1], best[2], round(best[0], 2)))
    sp, me = eval_span_L6h3(mag_best)
    print(f"  {label:38s}: span={sp:.2f}, max_err={me:.2f}")
    print("    H:(base, (R4,R3,R2,m4), err) =", [(c[0], c[1], c[2], c[3]) for c in chosen])

# WAIT A SECOND!! CHECK **ZERO-AND-OFFSET COST** OF `{R4, R3, R2}` ABOVE!!
# Look at the indicator functions a4(H), a3(H), a2(H)!!
# If a4(H) = [H in {6,7}] = m1 & m2 (q3!),
#    a3(H) = [H in {4,5}] = m1 & ~m2 (q2!)  -- OR [H in {4,5,7}]!
#    a2(H) = [H in {3,5,7}] = m3 & (m1 | m2)!
# WAIT A SECOND!! WHAT ABOUT *EVEN* SIMPLER:
#   Notice on H=6,7 (q3): slope = R4 (H=6) and R4+R2 (H=7) -> R4 is multiplied by `q3` (1 AND)
#   Notice on H=4,5 (q2): slope = R3 (H=4) and R3+R2 (H=5) -> R3 is multiplied by `q2` (0 EXTRA ANDs: m1^q3!)
#   Notice on H=3,5,7:    R2 is multiplied by `m3 & (m1|m2)` (1 AND: m3 & (m1^m2^q3)!)
#   WAIT A SECOND!! STOP EVERYTHING!!
#   IF YOU MULTIPLY `q3 * R4` AND `q2 * R3` *TOGETHER*:
#   `q3` AND `q2` ARE DISJOINT!! SO `q3 * R4 + q2 * R3` IS ONE SINGLE 4-BIT WORD:
#     bit 3 (wt 8): `q3 & m4`
#     bit 2 (wt 4): `(q3 & m5) ^ (q2 & m4)`
#     bit 1 (wt 2): `(q3 & m6) ^ (q2 & m5)`
#     bit 0 (wt 1): `(q3 & m7) ^ (q2 & m6)`
#   HOW MANY ANDs IS THAT?!
#     Wait: `q3*R4 + q2*R3` using ZERO-AND-OFFSET?
#     NO! USING **DIRECT MULTIPLICATION** FOR `R2` (ONLY 2 BITS `m4, m5` = 2 ANDs!!):
#       `k2 = m3 & (m1 | m2)` (1 AND!)
#       `k2 & m4` (1 AND!), `k2 & m5` (1 AND!) -> ONLY **3 ANDs** TOTAL!!
#     AND FOR `q3 * R4 + q2 * R3`:
#       Using ZERO-AND-OFFSET:
#       Wait: `2 * q3 * R4` -> `(R4 ^ q3 ^ s) + (R4 ^ ~s)` (ZERO ANDs for `R4`, 4-bit row!)
#       `2 * q2 * R3` -> `(R3 ^ q2 ^ s) + (R3 ^ ~s)` (ZERO ANDs for `R3`, 3-bit row!)
#       Wait: `R4 = 2*R3 + m7`, so `q3*R4 + q2*R3 = (2*q3 + q2)*R3 + q3*m7`!!
#       WAIT A SECOND!! CHECK THAT!!
#       - `R3 = 4*m4 + 2*m5 + m6` (ONLY 3 BITS!)
#       - `2*q3*R3` -> ZERO ANDs (just `R3 ^ q3 ^ s` @ cols 1..3 + `R3 ^ ~s` @ cols 1..3!)
#       - `1*q2*R3` -> ZERO ANDs (just `R3 ^ q2 ^ s` @ cols 0..2 + `R3 ^ ~s` @ cols 0..2!)
#       -Wait: `(R3 ^ ~s)` at cols 1..3 + `(R3 ^ ~s)` at cols 0..2 = `3 * (R3 ^ ~s)`!

# =============================================================================
# PART 2: TOP-DOWN DON'T-CARE GREEDY SYNTHESIS OF K-AND 6-BIT CUBIC mag[5..0]!!
# =============================================================================
print("\n=== PART 2: TOP-DOWN DON'T-CARE SYNTHESIS OF MINIMUM-AND 6-BIT mag[5..0] ===")
# Build a pool of ALL cheap expressions from a small shared AND basis!
# Basis variables: 1, m1, m2, m3, m4, m5, m6, m7 (8 linear basis vectors -> 256 linear combos!)
# Wait: for ANY target bit with forced0/forced1 (from don't-care interval!), check if it is:
#   - 0 ANDs (pure linear in current basis!), OR
#   - 1 AND (`L_a & L_b ^ L_c` in current basis!)!
# Let's check EVERY bit b5, b4, b3, b2, b1, b0 greedily with tol = 1.6, 1.9, 2.2!

def find_linear(f0, f1, basis):
    """Check if any XOR subset (plus optional 1) of basis separates f0 and f1."""
    k = len(basis)
    # Build all 2^k linear combos (k <= 14 -> fast in numpy!):
    # Better: pack into uint64 pair (lo64, hi64) for 128-bit bitset speed!
    m_care = f0 | f1
    # Bit-pack f1 and m_care into 2 uint64s:
    def pack(arr):
        v = 0
        for i in range(len(arr)):
            if arr[i]: v |= (1 << i)
        return v
    p_care = pack(m_care); p_f1 = pack(f1)
    pb = [pack(v) for v in basis]
    # Gaussian elimination over GF(2) on care positions!
    # Check if p_f1 is in span({p_care, pb_0 & p_care, ..., pb_{k-1} & p_care}):
    rows = [(p_care, 1)] + [(b & p_care, 1 << (i + 1)) for i, b in enumerate(pb)]
    piv = {}
    for val, comb in rows:
        v = val; c = comb
        while v:
            msb = v.bit_length() - 1
            if msb in piv:
                pv, pc = piv[msb]
                v ^= pv; c ^= pc
            else:
                piv[msb] = (v, c)
                break
    # Reduce p_f1:
    v = p_f1; c = 0
    while v:
        msb = v.bit_length() - 1
        if msb in piv:
            pv, pc = piv[msb]
            v ^= pv; c ^= pc
        else:
            return None
    # Reconstruct full 128-bit vector:
    res = np.full(128, c & 1, dtype=np.int64)
    for i in range(k):
        if (c >> (i + 1)) & 1:
            res ^= basis[i]
    return res, c

# Test how many ANDs are needed for b5, b4, b3, b2, b1, b0 starting from the 4-AND H3 basis {p12, p13, p23, p123}!!
# WAIT A SECOND!! Check with basis = [m1..m7, p12, p13, p23, p123] (ONLY 4 ANDs!!)
# For EVERY bit b5..b0, check if it is ALREADY 0 EXTRA ANDs (pure linear in basis!),
# or how many extra ANDs it needs!
p12 = m1 & m2; p13 = m1 & m3; p23 = m2 & m3; p123 = p12 & m3
base_names = ["m1","m2","m3","m4","m5","m6","m7","p12","p13","p23","p123"]
base_vecs  = [m1, m2, m3, m4, m5, m6, m7, p12, p13, p23, p123]

def dc_for_bit(bit, hi_val, tol):
    W = 1 << bit
    can0 = (hi_val + (W - 1) >= mag_hi - tol)
    can1 = (hi_val + W <= mag_lo + tol)
    f0 = can0 & (~can1)
    f1 = can1 & (~can0)
    bad = (~can0) & (~can1)
    return f0, f1, bad

# Try building b5, b4, b3, b2, b1, b0 with MINIMUM extra ANDs above {p12, p13, p23, p123}!
# Candidate extra ANDs of degree <= 1 in m4..m7 times ANY linear combo of H3 indicators (e0..e7 = linear in {1, m1..m3, p12..p123})!
# Wait: ANY single AND `L_H(H3) & L_R(m4..m7)` is JUST ONE `and_compute`!!
# There are ONLY 255 nonzero subsets of H3 (8 bits!) and 15 nonzero linear combos of (m4,m5,m6,m7) (or 31 with constant 1)!
H3_masks = [(H3 == h).astype(np.int64) for h in range(8)]
def subset_H(mask8):
    v = np.zeros(128, dtype=np.int64)
    for h in range(8):
        if (mask8 >> h) & 1: v |= H3_masks[h]
    return v

H_cands = [(m8, subset_H(m8)) for m8 in range(1, 256)]
# Also include useful R-terms: m4, m5, m6, m7, m4|m5, m4&m5, m4^m5, ...
R_lin_cands = []
for rm in range(1, 16):
    v = np.zeros(128, dtype=np.int64)
    nm = []
    for k, (mv, mn) in enumerate([(m4,"m4"),(m5,"m5"),(m6,"m6"),(m7,"m7")]):
        if (rm >> k) & 1:
            v ^= mv; nm.append(mn)
    R_lin_cands.append(("^".join(nm), v))

# For each tol, check b5, b4, b3, b2, b1, b0!
for tol in (1.7, 2.0, 2.3):
    print(f"\n--- Top-down greedy (starting with 4-AND H3 basis), tol={tol} ---")
    basis = list(base_vecs); names = list(base_names)
    hi_val = np.zeros(128, dtype=np.int64)
    extra_ands = 0
    ok_all = True
    for bit in range(5, -1, -1):
        f0, f1, bad = dc_for_bit(bit, hi_val, tol)
        if bad.any():
            print(f"  bit {bit}: INFEASIBLE (bad={bad.sum()})")
            ok_all = False; break
        # 1. Check 0 extra ANDs:
        lin_res = find_linear(f0, f1, basis)
        if lin_res is not None:
            vec, comb = lin_res
            hi_val += (vec << bit)
            print(f"  bit {bit}: 0 extra ANDs! (DC={128-f0.sum()-f1.sum()})")
            continue
        # 2. Check 1 extra AND of form `L_H & L_R` (or `L_H & (R_pair)`):
        found1 = None
        # Add current basis products with R_lin and H_cands:
        for rn, rv in R_lin_cands:
            for m8, hv in H_cands:
                prod = hv & rv
                res = find_linear(f0, f1, basis + [prod])
                if res is not None:
                    found1 = (f"H({m8:08b})&({rn})", prod, res[0])
                    break
            if found1: break
        if found1:
            gn, gvec, vec = found1
            basis.append(gvec); names.append(gn); extra_ands += 1
            hi_val += (vec << bit)
            print(f"  bit {bit}: +1 AND -> {gn}  (total ANDs so far = {4 + extra_ands})")
            continue
        # 3. Check 1 AND of form `H_m & (m_a & m_b)` or `(m_a | m_b)` (2 ANDs if m_a&m_b not yet in basis):
        found2 = None
        # Try pairs of R_lin_cands ANDed with H_cands (2 ANDs):
        # First try adding ONE R-AND (m4&m5, ~m4&~m5, m4&m6, m5&m6, ...) + 1 H-gate:
        r_prods = [
            ("m4&m5", m4 & m5), ("~m4&~m5", (1-m4)&(1-m5)),
            ("m4&~m5", m4&(1-m5)), ("~m4&m5", (1-m4)&m5),
            ("m5&m6", m5 & m6), ("~m5&~m6", (1-m5)&(1-m6)),
            ("m4&m6", m4 & m6), ("m4|(m5&m6)", m4 | (m5 & m6)),
        ]
        # Wait: first check if 2 ANDs of form `H_a & R_a` + `H_b & R_b` works!
        # Quick heuristic: for each H in 0..7, check how many R-linear bits are needed on that H!
        print(f"  bit {bit}: needs >= 2 extra ANDs! Per-H requirements (f0, f1, DC):")
        for h in range(8):
            sl = slice(16*h, 16*h+16)
            sf0, sf1 = f0[sl], f1[sl]
            # Check if constant 0 or 1 works on this H:
            if not sf1.any(): st = "const 0"
            elif not sf0.any(): st = "const 1"
            else:
                # check if single linear in m4..m7 works on this H:
                sub_res = find_linear(sf0, sf1, [m4[sl], m5[sl], m6[sl], m7[sl]])
                if sub_res is not None:
                    c = sub_res[1]
                    t = (["1"] if c&1 else []) + [nm for i, nm in enumerate(["m4","m5","m6","m7"]) if (c>>(i+1))&1]
                    st = "LIN(" + "^".join(t) + ")"
                else:
                    # print 16-char pattern!
                    pat = "".join("0" if sf0[j] else ("1" if sf1[j] else ".") for j in range(16))
                    st = f"NONLIN({pat})"
            print(f"    H={h}: {st}")
        ok_all = False; break
    if ok_all:
        sp, me = eval_span_L6h3(hi_val)
        print(f"  >>> COMPLETE! Total ANDs = {4 + extra_ands}, span(L6h3)={sp:.2f}, max_vs_64u3={me:.2f}")
