"""Targeted hunt for a Reverse NORM strictly beating fusion36's 5.75 T (3.00 build + 2.75 HMR)!
Tests:
  A) U7_std (3.00 T) on fusion36_m2 & fus_r1_m2: can a different L=5/L=6 route give >= 4 zero-T erasures (<= 2.00 T HMR -> <= 5.00 T total)?
  B) U7_P9 (3.00 T: P2, P3^P9, P4, P5, P6, P7, P8): search mod2 pairings + L=5/L=6 routes for >= 3 zero-T erasures (<= 2.00 T HMR -> <= 5.00 T total)!
  C) U6_3 (2.00 T on fusion36_m2) & U6_7 / U6_5 / U5 (1.00 T on rev_all): check exact erasable witnesses + total cost!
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
U7_35  = [f0, f1, f2, f3, f1 & f2, f0 & (f1 ^ (f1 & f2)), f0 & (f2 ^ (f1 & f2))]
U7_37  = [f0, f1, f2, f3, f1 & f2, f0 & (f1 ^ (f1 & f2)), f0 & f1 & f2]

def dual_checks(basis_masks):
    rows = [(m >> 1) for m in basis_masks]
    pivs = {}
    for w in rows:
        while w:
            p = w.bit_length() - 1
            if p not in pivs: pivs[p] = w; break
            w ^= pivs[p]
    for p in sorted(pivs):
        for q in pivs:
            if q != p and (pivs[q] >> p) & 1: pivs[q] ^= pivs[p]
    free = [c for c in range(9) if c not in pivs]
    checks = []
    for fc in free:
        v = (1 << fc)
        for p, w in pivs.items():
            if (w >> fc) & 1: v |= (1 << p)
        checks.append([k + 1 for k in range(9) if (v >> k) & 1])
    return len(pivs), checks

def dual_of_basis(basis_10, live_mask):
    bits_idx = [k for k in range(10) if (live_mask >> k) & 1]
    nb = len(bits_idx)
    rows = [sum((((w >> k) & 1) << j) for j, k in enumerate(bits_idx)) for w in basis_10]
    pivs = {}
    for w in rows:
        while w:
            p = w.bit_length() - 1
            if p not in pivs: pivs[p] = w; break
            w ^= pivs[p]
    for p in sorted(pivs):
        for q in pivs:
            if q != p and (pivs[q] >> p) & 1: pivs[q] ^= pivs[p]
    free = [c for c in range(nb) if c not in pivs]
    duals = []
    for fc in free:
        v = 1 << fc
        for p, w in pivs.items():
            if (w >> fc) & 1: v |= (1 << p)
        duals.append(sum((((v >> j) & 1) << k) for j, k in enumerate(bits_idx)))
    return duals

def sym_diffs(rt):
    sw_sym = [[0]*10 for _ in range(len(rt))]
    for k in range(10):
        st = [0]*k + [1 << i for i in range(11 - k)]
        for i in range(len(rt) - 1, -1, -1):
            a, b, m = rt[i]
            if (m >> k) & 1:
                sw_sym[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
    x_sym = [[(1 << p) if p < 11 - k else 0 for k in range(10)] for p in range(11)]
    return x_sym, sw_sym

def erasable_subspace_full(x_sym, sw_sym, basis_10):
    cols = x_sym + sw_sym
    n = len(cols)
    eqs = []
    for b in range(11):
        live_mask = ((1 << (11 - b)) - 1) & one_10
        for d10 in dual_of_basis(basis_10, live_mask):
            row = 0
            for j, col in enumerate(cols):
                par = 0
                for k in range(10):
                    if (d10 >> k) & 1: par ^= (col[k] >> b) & 1
                if par: row |= (1 << j)
            if row: eqs.append(row)
    pivs = {}
    for w in eqs:
        while w:
            p = w.bit_length() - 1
            if p not in pivs: pivs[p] = w; break
            w ^= pivs[p]
    for p in sorted(pivs):
        for q in pivs:
            if q != p and (pivs[q] >> p) & 1: pivs[q] ^= pivs[p]
    free = [c for c in range(n) if c not in pivs]
    ns = []
    for fc in free:
        v = 1 << fc
        for p, w in pivs.items():
            if (w >> fc) & 1: v |= (1 << p)
        ns.append(v)
    return ns

# Dataset for exact deg-2 check (train + test!)
rng = np.random.default_rng(77)
xs_list = [np.arange(1, 256, dtype=np.int64)]
for k in range(0, 7):
    lo = 1 << (20 - 2*k); hi = min(3133453, 1 << (22 - 2*k))
    xs_list.append(rng.integers(lo, hi, size=700, dtype=np.int64))
xs = np.unique(np.concatenate(xs_list))
N = len(xs)
ki = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
Xin = np.array([((xs << (2*ki)) >> b) & 1 for b in range(22)], dtype=np.uint8)
Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
Pb = {j: (ki >= j).astype(np.uint8) for j in range(1, 10)}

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

def pack(a):
    return int.from_bytes(np.packbits(a, bitorder='little'), 'little')

def eval_combo(lane, diffs, m):
    v = np.zeros(N, dtype=np.uint8)
    for j in range(11):
        if (m >> j) & 1: v ^= Xout[2*j + lane]
    for j in range(len(diffs)):
        if (m >> (11 + j)) & 1: v ^= diffs[j]
    return v

def is_deg2_fast(pvecs, aux_vecs, target):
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

def solve_sub(L, reqs_by_k, D, max_sw, chks, max_sols=10, max_conf=10000):
    pairs = [(a, b) for a in range(L) for b in range(a + 1, L)]
    P_cnt = len(pairs); pair_id = {p: i for i, p in enumerate(pairs)}
    nv = 0
    def new_v():
        nonlocal nv; nv += 1; return nv
    y = [[new_v() for _ in range(P_cnt)] for _ in range(D)]
    clauses = []
    for s in range(D):
        for w in range(L):
            inc = [y[s][pair_id[(min(w, u), max(w, u))]] for u in range(L) if u != w]
            for a_i in range(len(inc)):
                for b_i in range(a_i + 1, len(inc)): clauses.append([-inc[a_i], -inc[b_i]])
    all_y = [y[s][p] for s in range(D) for p in range(P_cnt)]
    ce = CardEnc.atmost(lits=all_y, bound=max_sw, top_id=nv, encoding=EncType.seqcounter)
    nv = max(nv, ce.nv); clauses.extend(ce.clauses)
    act = {k: [[new_v() for _ in range(P_cnt)] for _ in range(D)] for k in range(1, 10)}
    for k in range(1, 10):
        for s in range(D):
            for p in range(P_cnt): clauses.append([-act[k][s][p], y[s][p]])
    def add_xor_zero(lits):
        if len(lits) == 1: clauses.append([-lits[0]]); return
        cur = lits[0]
        for nxt in lits[1:-1]:
            aux = new_v()
            clauses.append([-cur, -nxt, -aux]); clauses.append([-cur, nxt, aux])
            clauses.append([cur, -nxt, aux]); clauses.append([cur, nxt, -aux])
            cur = aux
        clauses.append([-cur, lits[-1]]); clauses.append([cur, -lits[-1]])
    for s in range(D):
        for p in range(P_cnt):
            for chk in chks: add_xor_zero([act[k][s][p] for k in chk])
    for k, plist in reqs_by_k.items():
        for src, dst in plist:
            pos = [[None]*L for _ in range(D + 1)]
            for w in range(L): pos[0][w] = (w == src); pos[D][w] = (w == dst)
            for s in range(1, D):
                for w in range(L): pos[s][w] = new_v()
                clauses.append(list(pos[s]))
                for a_i in range(L):
                    for b_i in range(a_i + 1, L): clauses.append([-pos[s][a_i], -pos[s][b_i]])
            for s in range(D):
                for w in range(L):
                    pc = pos[s][w]
                    if pc is False: continue
                    touch = []
                    for u in range(L):
                        if u == w: continue
                        av = act[k][s][pair_id[(min(w, u), max(w, u))]]
                        touch.append(av)
                        pn = pos[s + 1][u]
                        if pn is True: continue
                        elif pn is False: clauses.append([-av] if pc is True else [-pc, -av])
                        else: clauses.append([-av, pn] if pc is True else [-pc, -av, pn])
                    ps = pos[s + 1][w]
                    if ps is True: continue
                    elif ps is False: clauses.append(list(touch) if pc is True else [-pc] + touch)
                    else: clauses.append([ps] + touch if pc is True else [-pc, ps] + touch)
    sols = []
    with Solver(name='cadical195', bootstrap_with=clauses) as slv:
        for _ in range(max_sols):
            slv.conf_budget(max_conf)
            if slv.solve_limited() is not True: break
            m = set(slv.get_model())
            sws = [(s, a, b, sum((1<<k) for k in range(1, 10) if act[k][s][p] in m))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
            sols.append([z for z in sws if z[3]])
            block = [-y[s][p] for s in range(D) for p in range(P_cnt) if y[s][p] in m]
            slv.add_clause(block)
    return sols

# TEST 1: First inspect fusion36's EXACT routes! Check which targets are deg-2 erasable (including q6, q5, q4, q2)!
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

# Notice in fusion36: P_1,2,4,Q5,6,Q7,8,Q9 where Q_i = P_i ^ P3!
Q5_10 = P10[5] ^ P10[3]; Q7_10 = P10[7] ^ P10[3]; Q9_10 = P10[9] ^ P10[3]
Q5_b = Pb[5] ^ Pb[3]; Q7_b = Pb[7] ^ Pb[3]; Q9_b = Pb[9] ^ Pb[3]

ex0, es0 = sym_diffs(fus_r0); ox1, os1 = sym_diffs(fus_r1)
ed0 = run_lane(fus_r0, 0); od1 = run_lane(fus_r1, 1)
print("=== Sanity check on fusion36's own (fus_r0, fus_r1) ===")
for nm, b10, pvecs, tgt in [
    ("Q9 @ 1,2,4,Q5,6,Q7,8", [one_10,P10[1],P10[2],P10[4],Q5_10,P10[6],Q7_10,P10[8]], [Pb[1],Pb[2],Pb[4],Q5_b,Pb[6],Q7_b,Pb[8]], Q9_b),
    ("P8 @ 1,2,4,Q5,6,Q7",   [one_10,P10[1],P10[2],P10[4],Q5_10,P10[6],Q7_10],        [Pb[1],Pb[2],Pb[4],Q5_b,Pb[6],Q7_b],        Pb[8]),
    ("Q7 @ 1,2,4,Q5,6",      [one_10,P10[1],P10[2],P10[4],Q5_10,P10[6]],              [Pb[1],Pb[2],Pb[4],Q5_b,Pb[6]],              Q7_b),
    ("P6 @ 1,2,4,Q5",        [one_10,P10[1],P10[2],P10[4],Q5_10],                     [Pb[1],Pb[2],Pb[4],Q5_b],                    Pb[6]),
    ("Q5 @ 1,2,4",           [one_10,P10[1],P10[2],P10[4]],                           [Pb[1],Pb[2],Pb[4]],                         Q5_b),
    ("P4 @ 1,2",             [one_10,P10[1],P10[2]],                                  [Pb[1],Pb[2]],                               Pb[4]),
]:
    ne = [m for m in erasable_subspace_full(ex0, es0, b10) if m >> 11]
    no = [m for m in erasable_subspace_full(ox1, os1, b10) if m >> 11]
    ve = [eval_combo(0, ed0, m) for m in ne]; vo = [eval_combo(1, od1, m) for m in no]
    ok = is_deg2_fast(pvecs, ve + vo, tgt)
    print(f"  {nm:24s}: erasable={len(ne)}e+{len(no)}o -> deg2={ok}")

# TEST 2: Check U7_P9 (3.00 T) on rev_all AND U6_3 (2.00 T) on fusion36_m2!
print("\n=== TEST 2: U6_3 (2.00 T!) on fusion36_m2 ===")
m2_fus = [(0,7,f0),(2,5,f0),(4,3,f0),(6,1,f0),(8,9,f0)]
r6_f = {}; r5_f = {}
for k in range(1, 10):
    st = list(range(11 - k)) + [None] * k
    for a, b, m in m2_fus:
        if (m >> k) & 1: st[a], st[b] = st[b], st[a]
    r6_f[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
    r5_f[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]

_, chk63 = dual_checks(U6_3)
s5_63 = solve_sub(5, r5_f, 3, 5, chk63, max_sols=6)
s6_63 = solve_sub(6, r6_f, 3, 7, chk63, max_sols=6)
print(f"  U6_3 on fusion36_m2: {len(s5_63)} L=5, {len(s6_63)} L=6 sols")

def build_rt(m2, s5, s6, flip=False):
    rt = list(m2)
    for _, a, b, m in s5: rt.append((2*a+1, 2*b+1, m))
    for _, a, b, m in s6: rt.append((2*a, 2*b, m))
    if flip:
        rt = [(10 - b, 10 - a, m) for a, b, m in reversed(rt)]
    return rt

# Check erasability on U6_3 routes (N and F)!
if s5_63 and s6_63:
    for fl1, fl2 in [(False, True), (True, True), (False, False)]:
        rt_e = build_rt(m2_fus, s5_63[0], s6_63[0], fl1)
        rt_o = build_rt(m2_fus, s5_63[0], s6_63[0], fl2)
        ex, es = sym_diffs(rt_e); ox, os = sym_diffs(rt_o)
        ed = run_lane(rt_e, 0); od = run_lane(rt_o, 1)
        hits = []
        for nm, plist, tgt in [
            ("q579", [1,2,3,4,6,8], Pb[5]^Pb[7]^Pb[9]),
            ("P9",   [1,2,3,4,6,8], Pb[9]),
            ("P8",   [1,2,3,4,6],   Pb[8]),
            ("P7",   [1,2,3,4,6],   Pb[7]),
            ("P6",   [1,2,3,4],     Pb[6]),
            ("P5",   [1,2,3,4],     Pb[5]),
            ("P4",   [1,2,3],       Pb[4]),
            ("P3",   [1,2],         Pb[3]),
        ]:
            b10 = [one_10] + [P10[j] for j in plist]
            ne = [m for m in erasable_subspace_full(ex, es, b10) if m >> 11]
            no = [m for m in erasable_subspace_full(ox, os, b10) if m >> 11]
            ve = [eval_combo(0, ed, m) for m in ne]; vo = [eval_combo(1, od, m) for m in no]
            if is_deg2_fast([Pb[j] for j in plist], ve + vo, tgt):
                hits.append(nm)
        print(f"  U6_3 (flip={fl1},{fl2}): deg2 hits = {hits}")

# TEST 3: U7_P9 (3.00 T!) on rev_all (allowing full U7_P9 controls in L=5 and L=6!)
print("\n=== TEST 3: U7_P9 (3.00 T: P2, P3^P9, P4, P5, P6, P7, P8) on rev_all ===")
m2_rev = [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]
r6_r = {}; r5_r = {}
for k in range(1, 10):
    st = list(range(11 - k)) + [None] * k
    for a, b, m in m2_rev:
        if (m >> k) & 1: st[a], st[b] = st[b], st[a]
    r6_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
    r5_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]

_, chk_p9 = dual_checks(U7_P9)
s5_p9 = solve_sub(5, r5_r, 3, 5, chk_p9, max_sols=10)
s6_p9 = solve_sub(6, r6_r, 3, 7, chk_p9, max_sols=10)
print(f"  U7_P9 on rev_all: {len(s5_p9)} L=5, {len(s6_p9)} L=6 sols")

# Check U7_P9 across a sample of (N, F) and (F, F) routes!
Q3_10 = P10[3] ^ P10[9]; Q3_b = Pb[3] ^ Pb[9]
for i5 in range(min(4, len(s5_p9))):
    for i6 in range(min(4, len(s6_p9))):
        rt_n = build_rt(m2_rev, s5_p9[i5], s6_p9[i6], False)
        rt_f = build_rt(m2_rev, s5_p9[i5], s6_p9[i6], True)
        for tag, re, ro in [(f"NF_{i5}_{i6}", rt_n, rt_f), (f"FF_{i5}_{i6}", rt_f, rt_f)]:
            ex, es = sym_diffs(re); ox, os = sym_diffs(ro)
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
                ne = [m for m in erasable_subspace_full(ex, es, b10) if m >> 11]
                no = [m for m in erasable_subspace_full(ox, os, b10) if m >> 11]
                ve = [eval_combo(0, ed, m) for m in ne]; vo = [eval_combo(1, od, m) for m in no]
                if is_deg2_fast(pvecs, ve + vo, tgt):
                    hits.append(nm)
            if len(hits) >= 2:
                print(f"  U7_P9 {tag}: deg2 hits ({len(hits)}) = {hits}")

print(f"\nDone in {time.time()-t0:.2f}s")
