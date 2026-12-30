# SPDX-License-Identifier: Apache-2.0
"""Search for ULTRA-LOW-AND (K = 3..10 ANDs!!) integer-linear combinations of m1..m7 and K AND gates
approximating 64*u^3 on all 128 bins (m1..m7) with TINY column heights (for direct FIVE fusion!)!
Every signed integer coefficient w * g is FREE (negative w = |w| * (~g) - |w|)!"""
import os, sys
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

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

# Linear basis (0 ANDs!): [1, m1, m2, m3, m4, m5, m6, m7]
lin_names = ["1", "m1", "m2", "m3", "m4", "m5", "m6", "m7"]
lin_vecs  = [np.ones(128), m1, m2, m3, m4, m5, m6, m7]

# Candidate AND gates (each has a dependency list so we count EXACT ANDs!):
# Pool of ALL degree-2 products m_i & m_j, AND key degree-3 products q3&m_k, p13&m_k, p23&m_k, p123&m_k!
q3 = m1 & m2; p13 = m1 & m3; p23 = m2 & m3; p123 = q3 & m3
cand_pool = [
    ("m1&m2",     m1 & m2,     []),
    ("m1&m3",     m1 & m3,     []),
    ("m2&m3",     m2 & m3,     []),
    ("m1&m4",     m1 & m4,     []),
    ("m2&m4",     m2 & m4,     []),
    ("m3&m4",     m3 & m4,     []),
    ("m1&m5",     m1 & m5,     []),
    ("m2&m5",     m2 & m5,     []),
    ("m3&m5",     m3 & m5,     []),
    ("m4&m5",     m4 & m5,     []),
    ("m1&m6",     m1 & m6,     []),
    ("m2&m6",     m2 & m6,     []),
    ("m1&m7",     m1 & m7,     []),
    ("q3&m3",     q3 & m3,     ["m1&m2"]),
    ("q3&m4",     q3 & m4,     ["m1&m2"]),
    ("q3&m5",     q3 & m5,     ["m1&m2"]),
    ("q3&m6",     q3 & m6,     ["m1&m2"]),
    ("q3&m7",     q3 & m7,     ["m1&m2"]),
    ("p13&m4",    p13 & m4,    ["m1&m3"]),
    ("p13&m5",    p13 & m5,    ["m1&m3"]),
    ("p23&m4",    p23 & m4,    ["m2&m3"]),
    ("p123&m4",   p123 & m4,   ["m1&m2", "q3&m3"]),
    ("p123&m5",   p123 & m5,   ["m1&m2", "q3&m3"]),
    ("p123&m6",   p123 & m6,   ["m1&m2", "q3&m3"]),
    ("q3&(m3^m4)",q3 & (m3^m4),["m1&m2"]),
    ("m1&(m2|m3)",m1 & (m2|m3),[]),  # wait: m1&(m2|m3) = m1 ^ (m1 & ~m2 & ~m3) -> 2 ANDs! Skip or list deps!
    ("m2&(m3^m4)",m2 & (m3^m4),[]),
    ("m1&(m3^m4)",m1 & (m3^m4),[]),
    ("m1&(m2^m3)",m1 & (m2^m3),[]),
    ("(m1^m2)&m3",(m1^m2)&m3,  []),
    ("(m1^m2)&m4",(m1^m2)&m4,  []),
    ("(m1^m3)&m4",(m1^m3)&m4,  []),
    ("(m2^m3)&m4",(m2^m3)&m4,  []),
    ("q3&(m4^m5)",q3 & (m4^m5),["m1&m2"]),
    ("q3&(m3^m5)",q3 & (m3^m5),["m1&m2"]),
    ("p123&(m4^m5)",p123&(m4^m5),["m1&m2","q3&m3"]),
]
# Note: in GF(2), (m1^m2)&m3 = (m1&m3)^(m2&m3) is a single 1-AND gate!
pool_map = {nm: (vec, deps) for nm, vec, deps in cand_pool}

def fit_linf(feat_vecs, round_int=True):
    """Minimax L_inf fit of tgt64 as linear combo of feat_vecs (plus rounding to int)."""
    F = np.column_stack(feat_vecs).astype(np.float64)
    k = F.shape[1]
    # min t s.t. F w - t <= tgt64, -F w - t <= -tgt64, F[0] w == 0 (mag(0)=0!), F[-1] w <= 62.5
    c = np.zeros(k + 1); c[-1] = 1.0
    A_ub = np.vstack([
        np.column_stack([F, -np.ones(128)]),
        np.column_stack([-F, -np.ones(128)]),
    ])
    b_ub = np.r_[tgt64, -tgt64]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None))
    w = res.x[:-1]
    err_cont = float(res.x[-1])
    if not round_int:
        return err_cont, w, F @ w
    wi = np.rint(w).astype(np.int64)
    # Local coordinate polish on integer weights wi to minimize max|F@wi - tgt64| (keeping max<=62, mag[0]==0):
    pred = (F @ wi).astype(np.int64)
    # shift constant wi[0] so pred[0] == 0 if possible, or minimize L_inf:
    best_e = float(np.max(np.abs(pred - tgt64)))
    for _ in range(3):
        improved = False
        for j in range(k):
            for step in (-1, 1):
                wn = wi.copy(); wn[j] += step
                pn = (F @ wn).astype(np.int64)
                if pn.min() < 0 or pn.max() > 62: continue
                e = float(np.max(np.abs(pn - tgt64)))
                if e < best_e - 1e-9:
                    best_e = e; wi = wn; pred = pn; improved = True
        if not improved: break
    return best_e, wi, pred

def count_ands(selected):
    need = set()
    def add(nm):
        need.add(nm)
        for d in pool_map[nm][1]:
            add(d)
    for nm in selected: add(nm)
    return len(need), sorted(need)

def col_profile(wi, names):
    """Count how many bits land in each binary column (U-col 0..5 -> P-col -1..4) for signed/unsigned weights!
    Note: for negative w, use w*x = |w|*(~x) - |w|, so bits are just binary digits of |w|!"""
    cols = [0] * 6
    for w, nm in zip(wi[1:], names[1:]):  # skip constant wi[0]
        aw = abs(int(w))
        for b in range(6):
            if (aw >> b) & 1:
                cols[b] += 1
    return cols

# 1. Greedy forward selection up to K = 10 ANDs!
print("=== GREEDY FORWARD SELECTION OF ULTRA-LOW-AND LINEAR+PRODUCT CUBICS ===")
# First check K = 0 (pure linear!):
e0, w0, p0 = fit_linf(lin_vecs)
print(f"K= 0 (pure linear) | err_int={e0:5.2f} | max={p0.max():2d} | w={list(zip(lin_names, w0.tolist()))}")

selected = []
for step in range(1, 11):
    # Try adding any candidate whose deps are already in selected (so +1 AND per step!):
    best = (1e9, None, None, None)
    for nm, vec, deps in cand_pool:
        if nm in selected: continue
        if not all(d in selected for d in deps): continue
        vecs = lin_vecs + [pool_map[s][0] for s in selected] + [vec]
        ec, wc, _ = fit_linf(vecs, round_int=False)
        if ec < best[0]:
            best = (ec, nm, vec, wc)
    ec, nm, vec, _ = best
    selected.append(nm)
    vecs = lin_vecs + [pool_map[s][0] for s in selected]
    names = lin_names + list(selected)
    ei, wi, pred = fit_linf(vecs, round_int=True)
    # Also compute exact L6h3 residual span!
    c3 = sgn * pred[M_bin]
    r = (sq_L6h3 + c3)[leg] - f_ideal[leg]
    sp = float(r.max() - r.min())
    cols = col_profile(wi, names)
    n_a, _ = count_ands(selected)
    terms = [(n, int(v)) for n, v in zip(names, wi) if v != 0]
    print(f"K={n_a:2d} (+{nm:13s}) | cont={ec:4.2f} int={ei:4.2f} | max={pred.max():2d} | span={sp:5.2f} | Ucols={cols} | terms={len(terms)-1}")
    if n_a in (4, 5, 6, 7, 8, 9, 10):
        print("     weights:", terms)

# 2. ALSO TEST: WHAT IF WE RESTRICT WEIGHTS TO **ONLY POWERS OF 2** (OR SMALL BIT-COUNT) SO TOTAL BITS PER COLUMN <= 2-3?!
# Wait: look at `Ucols` printed above! Every `w_i * g_i` has binary digits -> `Ucols[b]` is the number of bits at U-col b (P-col b-1)!
# Remember: a FULL ADDER (3:2 CSA) compresses 3 bits at col b to 1 bit at col b + 1 bit at col b+1 for 1 AND (2 T)!
# AND an EXISTING empty slot in row(6) or row(5) absorbs 1 bit for 0.00 T!!
print("\n=== ALSO TEST 2-LAYER BASIS (WITH m1|m2, m3|m4, m4|m5, etc.) ===")
# Check if adding `q3 = m1&m2` + 4..7 carefully chosen ANDs with SMALL column heights beats greedy!
for nm_set, feats in [
    ("4-AND: q3, p13, p23, p123 (pure H3!)", ["m1&m2", "m1&m3", "m2&m3", "q3&m3"]),
    ("5-AND: H3 + q3&m4", ["m1&m2", "m1&m3", "m2&m3", "q3&m3", "q3&m4"]),
    ("6-AND: H3 + q3&m4, m1&m4", ["m1&m2", "m1&m3", "m2&m3", "q3&m3", "q3&m4", "m1&m4"]),
    ("7-AND: H3 + q3&m4, m1&m4, q3&m5", ["m1&m2", "m1&m3", "m2&m3", "q3&m3", "q3&m4", "m1&m4", "q3&m5"]),
    ("8-AND: H3 + q3&m4, m1&m4, q3&m5, m1&m5", ["m1&m2", "m1&m3", "m2&m3", "q3&m3", "q3&m4", "m1&m4", "q3&m5", "m1&m5"]),
    ("8-AND-B: q3, p13, p123, q3&m4, m1&m4, q3&m5, p123&m4, m2&m3",
     ["m1&m2", "m1&m3", "q3&m3", "q3&m4", "m1&m4", "q3&m5", "p123&m4", "m2&m3"]),
    ("9-AND: H3 + q3&m4, m1&m4, q3&m5, m1&m5, p123&m4",
     ["m1&m2", "m1&m3", "m2&m3", "q3&m3", "q3&m4", "m1&m4", "q3&m5", "m1&m5", "p123&m4"]),
    ("7-AND-NOp23: q3, p13, p123, q3&m4, m1&m4, q3&m5, m1&m5",
     ["m1&m2", "m1&m3", "q3&m3", "q3&m4", "m1&m4", "q3&m5", "m1&m5"]),
    ("6-AND-Q: q3, p13, q3&m3, m1&m4, q3&m4, m1&m5",
     ["m1&m2", "m1&m3", "q3&m3", "m1&m4", "q3&m4", "m1&m5"]),
]:
    vecs = lin_vecs + [pool_map[s][0] for s in feats]
    names = lin_names + list(feats)
    ec, _, _ = fit_linf(vecs, round_int=False)
    ei, wi, pred = fit_linf(vecs, round_int=True)
    c3 = sgn * pred[M_bin]
    r = (sq_L6h3 + c3)[leg] - f_ideal[leg]
    sp = float(r.max() - r.min())
    cols = col_profile(wi, names)
    n_a, _ = count_ands(feats)
    print(f"  {nm_set:48s} | ANDs={n_a:2d} | cont={ec:4.2f} int={ei:4.2f} | span={sp:5.2f} | Ucols={cols}")
    print("     weights:", [(n, int(v)) for n, v in zip(names, wi) if v != 0])
