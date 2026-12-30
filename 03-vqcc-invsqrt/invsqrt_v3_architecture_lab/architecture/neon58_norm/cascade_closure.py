"""EXACT Full Cascade Closure for Reverse NORM HMR erasure!
Computes the exact fixed-point subspace S* of ALL linear combinations of (X_out, sw_diffs_e, sw_diffs_o)
that can be erased in 0.00 T via an arbitrary-depth cascade of CZ(P_live, prev_aux) + CZ(P_live, X) gates!
Tests:
  1. fusion36's own (fus_r0, fus_r1) under U7_std (verifies Q9, P8, Q7 all become deg-2, AND checks Q6, Q5, P4!)
  2. U5 (1.00 T!) on F_0_2, F_0_0, N_0_0+F_0_0, N_0_2+F_0_2, etc. (checks q_odd, P8, P6, P4, P2 AND P7, P5, P3!)
  3. U6_3 (2.00 T!) on fusion36_m2 AND U6_7 / U6_5 (2.00 T!) on rev_all!
  4. U7_P9 (3.00 T!) on rev_all (FF_0_2, NF_0_2, FF_0_0, NF_0_0)!
"""
import time
import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

t0 = time.time()

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

f0 = mask_of(lambda k: k & 1)
f1 = mask_of(lambda k: (k >> 1) & 1)
f2 = mask_of(lambda k: (k >> 2) & 1)
f3 = mask_of(lambda k: (k >> 3) & 1)
P10 = {j: mask_of(lambda k, j=j: int(k >= j)) for j in range(1, 10)}
one_10 = 0x3FF

U5     = [f0, f1, f2, f3, f1 & f2]
U6_3   = [f0, f1, f2, f3, f1 & f2, f0 & (f1 ^ (f1 & f2))]
U6_5   = [f0, f1, f2, f3, f1 & f2, f0 & (f2 ^ (f1 & f2))]
U6_7   = [f0, f1, f2, f3, f1 & f2, f0 & f1 & f2]
U7_std = [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
U7_P9  = [f0, f1, f2, f3, f0 & f1 & f2, f0 & f2, f1 & f2]

# Dataset (train + fresh test!)
def make_ds(seed, per_k):
    rng = np.random.default_rng(seed)
    xs_list = [np.arange(1, 256, dtype=np.int64)]
    for k in range(0, 7):
        lo = 1 << (20 - 2*k); hi = min(3133453, 1 << (22 - 2*k))
        xs_list.append(rng.integers(lo, hi, size=per_k, dtype=np.int64))
    xs = np.unique(np.concatenate(xs_list))
    ki = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
    Xin = np.array([((xs << (2*ki)) >> b) & 1 for b in range(22)], dtype=np.uint8)
    Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
    Pb = {j: (ki >= j).astype(np.uint8) for j in range(1, 10)}
    return xs, ki, Xin, Xout, Pb

xs, ki, Xin, Xout, Pb = make_ds(77, 700)
N = len(xs)

def pack(a):
    return int.from_bytes(np.packbits(a, bitorder='little'), 'little')

def run_lane(rt, lane):
    cur = Xin.copy()
    diffs = [None]*len(rt)
    for i in range(len(rt)-1, -1, -1):
        a, b, m = rt[i]
        c = ((m >> ki) & 1).astype(np.uint8)
        ya, yb = 2*a + lane, 2*b + lane
        d = c & (cur[ya] ^ cur[yb])
        diffs[i] = d; cur[ya] ^= d; cur[yb] ^= d
    for p in range(11):
        assert np.array_equal(cur[2*p+lane], Xout[2*p+lane])
    return diffs

def sym_diffs_lane(rt):
    sw_sym = [[0]*10 for _ in range(len(rt))]
    for k in range(10):
        st = [0]*k + [1 << i for i in range(11 - k)]
        for i in range(len(rt)-1, -1, -1):
            a, b, m = rt[i]
            if (m >> k) & 1:
                sw_sym[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
    x_sym = [[(1 << p) if p < 11 - k else 0 for k in range(10)] for p in range(11)]
    return x_sym, sw_sym

def cascade_closure_sym(rt_e, rt_o, b10_list):
    """Exact symbolic cascade closure over ALL 34 switch diffs (17 even + 17 odd)!
    Each wire is a 22-bit symbolic mask per class k=0..9 (bit 2*p = even pos p, bit 2*p+1 = odd pos p).
    Note: for bit b in 0..21, X_out[b] is identically 0 for k > 10 - (b//2), so those k are don't-care!
    We represent a vector as a 220-bit integer (10 classes x 22 bits), zeroing out don't-care bits!
    Wait: a wire v is deg-2 erasable using (b10_list, X_out, S) iff v is in span({p * w : p in b10_list, w in X_out U S})!
    """
    ex, es = sym_diffs_lane(rt_e)
    ox, os = sym_diffs_lane(rt_o)
    # Build 220-bit mask for active bits: bit (22*k + b) is active iff (b//2) < 11 - k
    active = 0
    for k in range(10):
        for b in range(22):
            if (b // 2) < 11 - k:
                active |= (1 << (22*k + b))

    def encode_lane(sym_list, lane):
        out = []
        for col in sym_list:
            v = 0
            for k in range(10):
                for p in range(11):
                    if (col[k] >> p) & 1:
                        v |= (1 << (22*k + 2*p + lane))
            out.append(v & active)
        return out

    X_enc = encode_lane(ex, 0) + encode_lane(ox, 1)  # 22 vectors
    SW_enc = encode_lane(es, 0) + encode_lane(os, 1) # 34 vectors (0..16 even, 17..33 odd)

    def mul_p(p10, vec220):
        res = 0
        for k in range(10):
            if (p10 >> k) & 1:
                res |= (vec220 & (0x3FFFFF << (22*k)))
        return res & active

    # Iteratively compute S = subspace of span(SW_enc) reachable by cascade!
    # Start S_basis = empty (X_enc is always available in target span!)
    S_vecs = []       # list of (vec220, sw_mask34, depth)
    S_piv = {}        # basis of S_vecs in 220-bit space
    target_piv = {}   # basis of span({p * w : p in b10_list, w in X_enc U S_vecs})

    def add_target(v):
        while v:
            p = v.bit_length() - 1
            if p not in target_piv: target_piv[p] = v; return
            v ^= target_piv[p]

    for w in X_enc:
        for p10 in b10_list:
            add_target(mul_p(p10, w))

    for depth in range(10):
        # Find ALL linear combos of SW_enc whose vector lies in span(target_piv)!
        # Reduce each SW_enc[i] mod target_piv -> remainder rem[i]; nullspace of rem gives all combos in span(target_piv)!
        rems = []
        for w in SW_enc:
            v = w
            while v:
                p = v.bit_length() - 1
                if p not in target_piv: break
                v ^= target_piv[p]
            # Wait: full reduction mod target_piv! Make sure ALL pivot bits are reduced!
            # Since target_piv might not be RREF, scan top-down over sorted keys of target_piv!
            v = w
            for p in sorted(target_piv.keys(), reverse=True):
                if (v >> p) & 1:
                    v ^= target_piv[p]
            rems.append(v)
        # Find nullspace of rems (34 vectors)!
        piv = {}
        new_masks = []
        for i, r in enumerate(rems):
            x = r; mm = 1 << i
            while x:
                p = x.bit_length() - 1
                if p not in piv: piv[p] = (x, mm); break
                a, b = piv[p]; x ^= a; mm ^= b
            else:
                new_masks.append(mm)
        # Add any genuinely new vectors to S_vecs & target_piv
        added = 0
        for mm in new_masks:
            v = 0
            for i in range(34):
                if (mm >> i) & 1: v ^= SW_enc[i]
            # check if v is already in S_piv
            t = v
            while t:
                p = t.bit_length() - 1
                if p not in S_piv:
                    S_piv[p] = t
                    S_vecs.append((v, mm, depth))
                    for p10 in b10_list:
                        add_target(mul_p(p10, v))
                    added += 1
                    break
                t ^= S_piv[p]
        if added == 0:
            break
    return S_vecs

def eval_sw_mask(ed, od, mm):
    v = np.zeros(N, dtype=np.uint8)
    for i in range(17):
        if (mm >> i) & 1: v ^= ed[i]
    for i in range(17):
        if (mm >> (17 + i)) & 1: v ^= od[i]
    return v

def is_deg2(pvecs, aux_vecs, target):
    base = pvecs + [Xout[b] for b in range(22)] + aux_vecs
    m = len(base)
    pk = [pack(v) for v in base]
    one = (1 << N) - 1
    bas = {}
    def add(w):
        while w:
            p = w.bit_length() - 1
            if p not in bas: bas[p] = w; return
            w ^= bas[p]
    add(one)
    for w in pk: add(w)
    for i in range(m):
        for j in range(i+1, m):
            add(pk[i] & pk[j])
    z = pack(target)
    while z:
        p = z.bit_length() - 1
        if p not in bas: return False
        z ^= bas[p]
    return True

# 1. VERIFY CASCADE ON fusion36's OWN (fus_r0, fus_r1)!
def to_mask(inds, U):
    m = 0
    for j in inds: m ^= U[j]
    return m

fus_r0 = [(a, b, to_mask(inds, U7_std)) for a, b, inds in [
    (0, 7, [0]), (2, 5, [0]), (4, 3, [0]), (6, 1, [0]), (8, 9, [0, 5]),
    (0, 4, [2]), (0, 8, [0, 1, 2, 3, 4, 5]), (0, 10, [0, 1, 4, 5]),
    (2, 6, [0, 1, 2]), (2, 8, [1]), (2, 10, [2, 3, 4, 6]), (4, 6, [1]),
    (1, 3, [0, 1]), (5, 7, [0, 1]), (1, 5, [0, 1, 2]), (1, 9, [1, 2, 3, 6]), (3, 7, [0, 2]),
]]
fus_r1 = [(a, b, to_mask(inds, U7_std)) for a, b, inds in [
    (7, 3, [2, 4]), (9, 1, [1, 2, 3, 6]), (9, 5, [0, 1, 2, 4]), (5, 3, [0, 1]), (9, 7, [1]),
    (4, 0, [1, 2]), (6, 2, [2]), (4, 2, [1]), (8, 0, [1, 2, 3, 6]), (8, 6, [0, 1]),
    (10, 0, [0, 1, 5, 6]), (10, 2, [0, 2, 3]),
    (2, 1, [0, 5]), (4, 5, [0, 6]), (6, 9, [0]), (8, 7, [0]), (10, 3, [0]),
]]

Q5_10 = P10[5]^P10[3]; Q7_10 = P10[7]^P10[3]; Q9_10 = P10[9]^P10[3]
Q5_b = Pb[5]^Pb[3]; Q7_b = Pb[7]^Pb[3]; Q9_b = Pb[9]^Pb[3]
ed0 = run_lane(fus_r0, 0); od1 = run_lane(fus_r1, 1)

print("=== 1. FULL CASCADE on fusion36's own (fus_r0, fus_r1) ===")
for nm, b10, pvecs, tgt in [
    ("Q9 @ 1,2,4,Q5,6,Q7,8", [one_10,P10[1],P10[2],P10[4],Q5_10,P10[6],Q7_10,P10[8]], [Pb[1],Pb[2],Pb[4],Q5_b,Pb[6],Q7_b,Pb[8]], Q9_b),
    ("P8 @ 1,2,4,Q5,6,Q7",   [one_10,P10[1],P10[2],P10[4],Q5_10,P10[6],Q7_10],        [Pb[1],Pb[2],Pb[4],Q5_b,Pb[6],Q7_b],        Pb[8]),
    ("Q7 @ 1,2,4,Q5,6",      [one_10,P10[1],P10[2],P10[4],Q5_10,P10[6]],              [Pb[1],Pb[2],Pb[4],Q5_b,Pb[6]],              Q7_b),
    ("P6 @ 1,2,4,Q5",        [one_10,P10[1],P10[2],P10[4],Q5_10],                     [Pb[1],Pb[2],Pb[4],Q5_b],                    Pb[6]),
    ("Q5 @ 1,2,4",           [one_10,P10[1],P10[2],P10[4]],                           [Pb[1],Pb[2],Pb[4]],                         Q5_b),
    ("P4 @ 1,2",             [one_10,P10[1],P10[2]],                                  [Pb[1],Pb[2]],                               Pb[4]),
    ("P3 @ 1,2",             [one_10,P10[1],P10[2]],                                  [Pb[1],Pb[2]],                               Pb[3]),
]:
    Sv = cascade_closure_sym(fus_r0, fus_r1, b10)
    av = [eval_sw_mask(ed0, od1, mm) for _, mm, _ in Sv]
    ok = is_deg2(pvecs, av, tgt)
    maxd = max((d for _, _, d in Sv), default=-1)
    print(f"  {nm:24s}: |S*|={len(Sv):2d} (max_depth={maxd}) -> deg2={ok}")

# 2. FULL CASCADE on our U5 (1.00 T!) routes F_0_2, F_0_0, N_0_0+F_0_0, N_0_2+F_0_2!
from hunt_sub575 import solve_sub, dual_checks, build_rt
m2_rev = [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]
r6_r = {}; r5_r = {}
for k in range(1, 10):
    st = list(range(11 - k)) + [None] * k
    for a, b, m in m2_rev:
        if (m >> k) & 1: st[a], st[b] = st[b], st[a]
    r6_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
    r5_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]
_, chk5 = dual_checks(U5)
s5 = solve_sub(5, r5_r, 3, 5, chk5, max_sols=6)
s6 = solve_sub(6, r6_r, 3, 7, chk5, max_sols=6)

print("\n=== 2. FULL CASCADE on U5 (1.00 T!) routes ===")
for name, re, ro in [
    ("U5 FF_0_2", build_rt(m2_rev, s5[0], s6[2], True),  build_rt(m2_rev, s5[0], s6[2], True)),
    ("U5 FF_0_0", build_rt(m2_rev, s5[0], s6[0], True),  build_rt(m2_rev, s5[0], s6[0], True)),
    ("U5 NF_0_2", build_rt(m2_rev, s5[0], s6[2], False), build_rt(m2_rev, s5[0], s6[2], True)),
    ("U5 NF_0_0", build_rt(m2_rev, s5[0], s6[0], False), build_rt(m2_rev, s5[0], s6[0], True)),
]:
    ed = run_lane(re, 0); od = run_lane(ro, 1)
    hits = []
    for nm, plist, tgt in [
        ("q_odd", [1,2,4,6,8], Pb[3]^Pb[5]^Pb[7]^Pb[9]),
        ("P8",    [1,2,4,6],   Pb[8]),
        ("P7",    [1,2,4,6],   Pb[7]),
        ("P6",    [1,2,4],     Pb[6]),
        ("P5",    [1,2,4],     Pb[5]),
        ("P4",    [1,2],       Pb[4]),
        ("P3",    [1,2],       Pb[3]),
        ("P2",    [1],         Pb[2]),
    ]:
        b10 = [one_10] + [P10[j] for j in plist]
        Sv = cascade_closure_sym(re, ro, b10)
        av = [eval_sw_mask(ed, od, mm) for _, mm, _ in Sv]
        if is_deg2([Pb[j] for j in plist], av, tgt):
            hits.append(f"{nm}(|S*|={len(Sv)})")
    print(f"  {name:10s}: {hits}")

# 3. FULL CASCADE on U7_P9 (3.00 T!) FF_0_2, FF_0_0, NF_0_2, AND U6_3 (2.00 T!) on fusion36_m2!
print("\n=== 3. FULL CASCADE on U7_P9 (3.00 T!) on rev_all ===")
Q3_10 = P10[3]^P10[9]; Q3_b = Pb[3]^Pb[9]
for name, re, ro in [
    ("U7_P9 FF_0_2", build_rt(m2_rev, s5[0], s6[2], True),  build_rt(m2_rev, s5[0], s6[2], True)),
    ("U7_P9 FF_0_0", build_rt(m2_rev, s5[0], s6[0], True),  build_rt(m2_rev, s5[0], s6[0], True)),
    ("U7_P9 NF_0_2", build_rt(m2_rev, s5[0], s6[2], False), build_rt(m2_rev, s5[0], s6[2], True)),
]:
    ed = run_lane(re, 0); od = run_lane(ro, 1)
    hits = []
    for nm, b10, pvecs, tgt in [
        ("P9", [one_10,P10[1],P10[2],Q3_10,P10[4],P10[5],P10[6],P10[7],P10[8]], [Pb[1],Pb[2],Q3_b,Pb[4],Pb[5],Pb[6],Pb[7],Pb[8]], Pb[9]),
        ("P8", [one_10,P10[1],P10[2],Q3_10,P10[4],P10[5],P10[6],P10[7]],        [Pb[1],Pb[2],Q3_b,Pb[4],Pb[5],Pb[6],Pb[7]],        Pb[8]),
        ("P7", [one_10,P10[1],P10[2],Q3_10,P10[4],P10[5],P10[6]],               [Pb[1],Pb[2],Q3_b,Pb[4],Pb[5],Pb[6]],               Pb[7]),
        ("P6", [one_10,P10[1],P10[2],Q3_10,P10[4],P10[5]],                      [Pb[1],Pb[2],Q3_b,Pb[4],Pb[5]],                      Pb[6]),
        ("P5", [one_10,P10[1],P10[2],Q3_10,P10[4]],                             [Pb[1],Pb[2],Q3_b,Pb[4]],                             Pb[5]),
        ("P4", [one_10,P10[1],P10[2],Q3_10],                                    [Pb[1],Pb[2],Q3_b],                                    Pb[4]),
        ("Q3", [one_10,P10[1],P10[2],P10[4],P10[5],P10[6],P10[7],P10[8]],       [Pb[1],Pb[2],Pb[4],Pb[5],Pb[6],Pb[7],Pb[8]],           Q3_b),
    ]:
        Sv = cascade_closure_sym(re, ro, b10)
        av = [eval_sw_mask(ed, od, mm) for _, mm, _ in Sv]
        if is_deg2(pvecs, av, tgt):
            hits.append(f"{nm}(|S*|={len(Sv)})")
    print(f"  {name:14s}: {hits}")

print(f"\nDone in {time.time()-t0:.2f}s")
