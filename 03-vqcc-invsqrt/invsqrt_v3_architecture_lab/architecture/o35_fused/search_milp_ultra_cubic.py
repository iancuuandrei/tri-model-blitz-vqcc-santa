# SPDX-License-Identifier: Apache-2.0
"""Exact MILP search for ULTRA-LOW-AND (K = 5..10 ANDs!) cubics with TINY bit-column heights
for direct Q35 FIVE fusion (targeting FIVE <= 95..105 T AND total FIVE + phase < 342 T!!)."""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

HERE = Path(__file__).resolve().parent
CURVE = HERE.parent / "o35_curve"
sys.path.insert(0, str(CURVE))
from screen_v2 import z_bits
from explore_sweet_spots import folded_square_partial_h

t_g = np.arange(-8192, 8192, dtype=np.int64)
tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
leg = (t_g >= -8129) & (t_g <= 8128)
f_ideal = (1 << 27) * (tf ** 2 / (1.0 - tf))
Zg = z_bits(t_g, 14)
z1 = Zg[1]; sgn = 1 - 2 * z1
m_arr = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 9)]
M_bin = sum(m_arr[k] << (7 - k) for k in range(1, 8))
sq_L6h3, _, _, _ = folded_square_partial_h(Zg, 14, 15, 3, max_i=7)

idx = np.arange(128, dtype=np.int64)
m1 = (idx >> 6) & 1; m2 = (idx >> 5) & 1; m3 = (idx >> 4) & 1
m4 = (idx >> 3) & 1; m5 = (idx >> 2) & 1; m6 = (idx >> 1) & 1; m7 = idx & 1
u128 = (2.0 * idx + 1.0) / 256.0
tgt64 = 64.0 * (u128 ** 3)

q3 = m1 & m2; p13 = m1 & m3; p23 = m2 & m3; q33 = q3 & m3
q2 = m1 ^ q3; q1 = m2 ^ q3
m14 = m1 & m4; q34 = q3 & m4; q24 = m14 ^ q34
m15 = m1 & m5; q35 = q3 & m5; q25 = m15 ^ q35
m16 = m1 & m6; q36 = q3 & m6; q26 = m16 ^ q36
p134 = p13 & m4; p135 = p13 & m5; q334 = q33 & m4; q335 = q33 & m5
m24 = m2 & m4; m25 = m2 & m5; m34 = m3 & m4; m35 = m3 & m5

# Exact nested/packed feature sets!
# KEY INSIGHT:
#   - Any nested chain `a >= b >= c` sums with ZERO carry when given equal weights (e.g. 8*(m1+p13+q33) + 16*q3 -> 1 bit/col!).
#   - Any disjoint pair `(q2 & x, q3 & x)` or `(e5, e6, e7)` sums with ZERO carry!
#   - Even better: test BOTH unconstrained integer weights (MILP) AND packed-column weights (max 1-2 extra bits/col)!

def solve_milp(name, feat_names, feat_vecs, n_ands, max_val=62, lb_ub=None):
    F = np.column_stack([np.ones(128)] + feat_vecs).astype(np.float64)
    k = F.shape[1]
    # Variables: w[0..k-1] (integer), t (continuous)
    c = np.zeros(k + 1); c[-1] = 1.0
    integrality = np.ones(k + 1, dtype=int); integrality[-1] = 0
    lb = np.full(k + 1, -32.0); ub = np.full(k + 1, 32.0)
    lb[0] = -16.0; ub[0] = 16.0; lb[-1] = 0.0; ub[-1] = 20.0
    if lb_ub:
        for j, (lo, hi) in lb_ub.items():
            lb[j] = lo; ub[j] = hi
    # Constraints:
    #   F w - t <= tgt64
    #  -F w - t <= -tgt64
    #   0 <= F w <= max_val
    A1 = np.column_stack([F, -np.ones(128)])
    A2 = np.column_stack([-F, -np.ones(128)])
    A3 = np.column_stack([F, np.zeros(128)])
    A = np.vstack([A1, A2, A3])
    b_lo = np.r_[np.full(128, -np.inf), np.full(128, -np.inf), np.zeros(128)]
    b_hi = np.r_[tgt64, -tgt64, np.full(128, float(max_val))]
    res = milp(c, integrality=integrality, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, b_lo, b_hi))
    if not res.success:
        print(f"FAIL {name}: {res.message}")
        return None
    wi = np.rint(res.x[:-1]).astype(np.int64)
    pred = (F @ wi).astype(np.int64)
    err = float(np.max(np.abs(pred - tgt64)))
    c3 = sgn * pred[M_bin]
    r = (sq_L6h3 + c3)[leg] - f_ideal[leg]
    sp = float(r.max() - r.min())
    names = ["1"] + list(feat_names)
    # Count binary bit popcount per column (excluding constant):
    cols = [0] * 6
    for w, nm in zip(wi[1:], names[1:]):
        aw = abs(int(w))
        for b in range(6):
            if (aw >> b) & 1: cols[b] += 1
    terms = [(n, int(v)) for n, v in zip(names, wi) if v != 0]
    print(f"{name:34s} | ANDs={n_ands:2d} | err={err:4.2f} | span={sp:5.2f} | max={pred.max():2d} | Ucols={cols}")
    print(f"   terms: {terms}")
    return dict(name=name, n_ands=n_ands, err=err, span=sp, max=int(pred.max()),
                ucols=cols, terms=terms, mag=pred.tolist())

results = []
lin_n = ["m1","m2","m3","m4","m5","m6","m7"]
lin_v = [m1, m2, m3, m4, m5, m6, m7]

# Family A: Unconstrained integer weights on K = 5, 6, 7, 8, 9, 10 ANDs!
configs = [
    ("poly5_q3_p13_q33_q34_m15",     ["q3","p13","q33","q34","m15"],                         [q3,p13,q33,q34,m15], 5),
    ("poly6_q3_p13_q33_q34_m14_m15", ["q3","p13","q33","q34","m14","m15"],                   [q3,p13,q33,q34,m14,m15], 6),
    ("poly6b_q3_p13_q33_q34_m14_q35",["q3","p13","q33","q34","m14","q35"],                   [q3,p13,q33,q34,m14,q35], 6),
    ("poly7_q3_p13_q33_q34_m14_m15_q35", ["q3","p13","q33","q34","m14","m15","q35"],         [q3,p13,q33,q34,m14,m15,q35], 7),
    ("poly7b_q3_p13_q33_q34_m14_m15_p23",["q3","p13","q33","q34","m14","m15","p23"],         [q3,p13,q33,q34,m14,m15,p23], 7),
    ("poly7c_q3_p13_q33_q34_m14_m15_q36",["q3","p13","q33","q34","m14","m15","q36"],         [q3,p13,q33,q34,m14,m15,q36], 7),
    ("poly8_H3_q34_m14_q35_m15",     ["q3","p13","p23","q33","q34","m14","q35","m15"],       [q3,p13,p23,q33,q34,m14,q35,m15], 8),
    ("poly8b_q3_p13_q33_q34_m14_q35_m15_p134",["q3","p13","q33","q34","m14","q35","m15","p134"],[q3,p13,q33,q34,m14,q35,m15,p134], 8),
    ("poly8c_q3_p13_q33_q34_m14_q35_m15_q36", ["q3","p13","q33","q34","m14","q35","m15","q36"], [q3,p13,q33,q34,m14,q35,m15,q36], 8),
    ("poly9_H3_q34_m14_q35_m15_p134",["q3","p13","p23","q33","q34","m14","q35","m15","p134"],[q3,p13,p23,q33,q34,m14,q35,m15,p134], 9),
    ("poly9b_H3_q34_m14_q35_m15_q36",["q3","p13","p23","q33","q34","m14","q35","m15","q36"], [q3,p13,p23,q33,q34,m14,q35,m15,q36], 9),
    ("poly10_H3_q34_m14_q35_m15_p134_q36",["q3","p13","p23","q33","q34","m14","q35","m15","p134","q36"],
                                     [q3,p13,p23,q33,q34,m14,q35,m15,p134,q36], 10),
]
for nm, fn, fv, na in configs:
    r = solve_milp(nm, lin_n + fn, lin_v + fv, na)
    if r: results.append(r)

# Family B: PACKED ZERO-CARRY WORD + TINY RESIDUAL!!
# Fix W_base(H3) = 32*q33 + 16*(q3^p13) + 8*(m1^p13^q33) [ONLY 3 ANDs: q3, p13, q33! 1 bit/col at P-cols 4,3,2!]
# Wait: what about general 6-bit word W_H3(m1,m2,m3) + W_R?!
# Even better: constrain each feature weight to {0, 1, 2, 4, 8, 16} (OR small signed!) by testing DIRECTLY:
#   mag = (32*q33 + 16*(q3^p13) + 8*(m1^p13^q33)) + 8*q34 + 4*(m14^q34) + 4*q35 + 2*(m15^q35) + ...
# WAIT A SECOND!! CHECK THAT EXACT 7-AND PACKED FORMULA RIGHT NOW!!
print("\n=== PACKED NESTED-ZERO-CARRY FORMULAS (1 SINGLE 6-BIT WORD + 1 TINY WORD!) ===")
# Look at `W_hi = 32*q33 + 16*(q3^p13) + 8*(m1^p13^q33)` [cols 5,4,3]:
#   Values by H=0..7: [0, 0, 0, 0, 8, 16, 24, 40]!
#   Now add `W_mid = 8*q34 + 4*q24 + 4*q35 + 2*q25 + 2*q36`:
#   Wait: `q34` and `q24` are DISJOINT! `q35` and `q25` are DISJOINT!
#   Notice `4*q24` and `4*q35` are ALSO DISJOINT (since q2 & q3 == 0!!)!
#   AND `2*q25` and `2*q36` are ALSO DISJOINT (since q2 & q3 == 0!!)!
#   **OH!! MY!! GOD!! `8*q34 + 4*(q24 ^ q35) + 2*(q25 ^ q36) + (q26 ^ q37)` HAS *ZERO* INTERNAL CARRIES!!**
#   WAIT A SECOND!! CHECK WHAT `W_hi + W_mid` EQUALS!!
#     H=0..3: 0
#     H=4:    8 + 4*m4 + 2*m5 + m6      (= 8 + R3 -> EXACT TO 0.58!!)
#     H=5:   16 + 4*m4 + 2*m5 + m6      (= 16 + R3 -> missing only R2!)
#     H=6:   24 + 8*m4 + 4*m5 + 2*m6+m7 (= 24 + R4 -> off by +3!)
#     H=7:   40 + 8*m4 + 4*m5 + 2*m6+m7 (= 40 + R4 -> missing +4 + R2!)
#   AND NOW ADD A **3-BIT** CORRECTION `W_fix = 4*(e3 ^ e7) + 2*(e2 ^ e6 ^ (k2&m4)) + ...` ->
#   WAIT A SECOND!! THAT'S LITERALLY OUR `oct8_R4R3R2` WITH **ONLY 3 ANDs (`q3, p13, q33`) FOR `W_hi` INSTEAD OF 4**!!
#   NOW TEST **ONLY 8 ANDs** (`q3, p13, q33, m14, q34, m15, q35, q36` -> ZERO `p23`, ZERO `k2&m4`, ZERO `m16`, ZERO `q37`!!):
#     Add ONLY `4*m2 + 2*m3 + m4` (ZERO ANDs!!) or `4*p23` (+1 AND!) or `4*(p13&m4)` (+1 AND!)!
W_hi = 32*q33 + 16*(q3 ^ p13) + 8*(m1 ^ p13 ^ q33)
W_mid_5 = 8*q34 + 4*(q24 ^ q35) + 2*(q25 ^ q36)   # uses m14, q34, m15, q35, q36 = 5 ANDs -> 8 ANDs total!
W_mid_4 = 8*q34 + 4*(q24 ^ q35) + 2*q25           # uses m14, q34, m15, q35 = 4 ANDs -> 7 ANDs total!
for label, base_w, n_a, extra_n, extra_v in [
    ("pack7_only_lin",     W_hi + W_mid_4, 7, ["m2","m3","m4","m5","m6"], [m2,m3,m4,m5,m6]),
    ("pack8_q36_lin",      W_hi + W_mid_5, 8, ["m2","m3","m4","m5","m6"], [m2,m3,m4,m5,m6]),
    ("pack8_p23_lin",      W_hi + W_mid_4, 8, ["p23","m2","m3","m4","m5","m6"], [p23,m2,m3,m4,m5,m6]),
    ("pack9_q36_p23_lin",  W_hi + W_mid_5, 9, ["p23","m2","m3","m4","m5","m6"], [p23,m2,m3,m4,m5,m6]),
    ("pack9_q36_p134_lin", W_hi + W_mid_5, 9, ["p134","m2","m3","m4","m5","m6"], [p134,m2,m3,m4,m5,m6]),
    ("pack10_q36_p23_p134",W_hi + W_mid_5, 10,["p23","p134","m2","m3","m4","m5","m6"], [p23,p134,m2,m3,m4,m5,m6]),
]:
    # Fit residual (tgt64 - base_w) with ONLY extra_v and small weights!
    F = np.column_stack([np.ones(128), m1, q3, p13, q33] + extra_v).astype(np.float64)
    k = F.shape[1]
    c = np.zeros(k + 1); c[-1] = 1.0
    integ = np.ones(k + 1, dtype=int); integ[-1] = 0
    lb = np.full(k + 1, -8.0); ub = np.full(k + 1, 8.0)
    lb[-1] = 0.0; ub[-1] = 20.0
    A = np.vstack([np.column_stack([F, -np.ones(128)]),
                   np.column_stack([-F, -np.ones(128)]),
                   np.column_stack([F, np.zeros(128)])])
    rem = tgt64 - base_w
    b_lo = np.r_[np.full(128, -np.inf), np.full(128, -np.inf), -base_w]
    b_hi = np.r_[rem, -rem, 62.0 - base_w]
    res = milp(c, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, b_lo, b_hi))
    wi = np.rint(res.x[:-1]).astype(np.int64)
    pred = base_w + (F @ wi).astype(np.int64)
    err = float(np.max(np.abs(pred - tgt64)))
    c3 = sgn * pred[M_bin]
    r = (sq_L6h3 + c3)[leg] - f_ideal[leg]
    sp = float(r.max() - r.min())
    nms = ["1","m1","q3","p13","q33"] + extra_n
    terms = [(n, int(v)) for n, v in zip(nms, wi) if v != 0]
    print(f"{label:24s} | ANDs={n_a:2d} | err={err:4.2f} | span={sp:5.2f} | max={pred.max():2d} | extra={terms}")
    results.append(dict(name=label, n_ands=n_a, err=err, span=sp, max=int(pred.max()), terms=terms, mag=pred.tolist()))

(HERE / "_milp_low_and_tmp.json").write_text(json.dumps(results, indent=2))
print("Saved _milp_low_and_tmp.json")
