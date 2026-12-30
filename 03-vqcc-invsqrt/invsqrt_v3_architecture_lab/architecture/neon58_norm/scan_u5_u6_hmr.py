"""Comprehensive fast scanner for 1-product U5 (1.0 T), 2-product U6 (2.0 T), and 3-product U7 (3.0 T)
Reverse NORM using U5 17-switch routes (zero extra switches, exact Q<=36 wire budget check!).
"""
import time
import numpy as np
from pysat.solvers import Solver
from pysat.card import CardEnc, EncType

t0 = time.time()

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

f10 = [mask_of(lambda k, j=j: (k >> j) & 1) for j in range(4)]
U5_10 = [f10[0], f10[1], f10[2], f10[3], f10[1] & f10[2]]
P10 = {j: mask_of(lambda k, j=j: int(k >= j)) for j in range(1, 10)}
one_10 = 0x3FF

def gf2_basis(rows):
    b = {}
    for r in rows:
        x = r
        while x:
            p = x.bit_length() - 1
            if p not in b: b[p] = x; break
            x ^= b[p]
    return b

def in_span(b, x):
    while x:
        p = x.bit_length() - 1
        if p not in b: return False
        x ^= b[p]
    return True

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

_, chks5 = dual_checks(U5_10)

def enumerate_sub_u5(L, reqs_by_k, D, max_sw, max_sols=8):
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
            for chk in chks5: add_xor_zero([act[k][s][p] for k in chk])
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
            if not slv.solve(): break
            m = set(slv.get_model())
            sws = [(s, a, b, sum((1<<k) for k in range(1, 10) if act[k][s][p] in m))
                   for s in range(D) for p, (a, b) in enumerate(pairs) if y[s][p] in m]
            sols.append([z for z in sws if z[3]])
            block = [-y[s][p] for s in range(D) for p in range(P_cnt) if y[s][p] in m]
            slv.add_clause(block)
    return sols

mod2 = [(0, 9, f10[0]), (2, 7, f10[0]), (4, 5, f10[0]), (6, 3, f10[0]), (8, 1, f10[0])]
r6 = {}; r5 = {}
for k in range(1, 10):
    st = list(range(11 - k)) + [None] * k
    for a, b, m in mod2:
        if (m >> k) & 1: st[a], st[b] = st[b], st[a]
    r6[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
    r5[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]

sols5 = enumerate_sub_u5(5, r5, 3, 5, max_sols=12)
sols6 = enumerate_sub_u5(6, r6, 3, 7, max_sols=12)
print(f"SAT found {len(sols5)} L=5, {len(sols6)} L=6 U5 sols in {time.time()-t0:.2f}s")

def make_route(s5, s6, flip=False):
    rt = list(mod2)
    for _, a, b, m in s5: rt.append((2*a+1, 2*b+1, m))
    for _, a, b, m in s6: rt.append((2*a, 2*b, m))
    if flip:
        rt = [(10 - b, 10 - a, m) for a, b, m in reversed(rt)]
    return rt

# Sample dataset (all x=1..63 + 350 per class)
rng = np.random.default_rng(77)
xs_list = [np.arange(1, 64, dtype=np.int64)]
for k in range(0, 8):
    lo = 1 << (20 - 2 * k)
    hi = min(3133453, 1 << (22 - 2 * k))
    xs_list.append(rng.integers(lo, hi, size=350, dtype=np.int64))
xs = np.unique(np.concatenate(xs_list))
N = len(xs)
k_inv = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
X_in = xs << (2 * k_inv)
X_bits = np.array([(X_in >> b) & 1 for b in range(22)], dtype=np.uint8)
X_out = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
P_bits = {j: (k_inv >= j).astype(np.uint8) for j in range(1, 10)}
Xe = [X_out[2*i] for i in range(11)]
Xo = [X_out[2*i+1] for i in range(11)]
X_list = [X_out[b] for b in range(22)]

def sym_diffs(rt):
    sw_sym = [[0]*10 for _ in range(17)]
    for k in range(10):
        st = [0]*k + [1 << i for i in range(11 - k)]
        for i in range(16, -1, -1):
            a, b, m = rt[i]
            if (m >> k) & 1:
                sw_sym[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
    x_sym = [[(1 << p) if p < 11 - k else 0 for k in range(10)] for p in range(11)]
    return x_sym, sw_sym

def run_lane(rt, lane):
    cur = X_bits.copy()
    diffs = [None]*17
    for i in range(16, -1, -1):
        a, b, m = rt[i]
        ctrl = ((m >> k_inv) & 1).astype(np.uint8)
        ya, yb = 2 * a + lane, 2 * b + lane
        d = ctrl & (cur[ya] ^ cur[yb])
        diffs[i] = d
        cur[ya] ^= d; cur[yb] ^= d
    return diffs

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

def erasable_subspace(x_sym, sw_sym, basis_10):
    cols = x_sym + sw_sym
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
    free = [c for c in range(28) if c not in pivs]
    nulls = []
    for fc in free:
        v = 1 << fc
        for p, w in pivs.items():
            if (w >> fc) & 1: v |= (1 << p)
        if v >> 11: nulls.append(v)
    return nulls

def eval_combo(x_arrs, sw_arrs, mask28):
    v = np.zeros(N, dtype=np.uint8)
    for j in range(11):
        if (mask28 >> j) & 1: v ^= x_arrs[j]
    for j in range(17):
        if (mask28 >> (11 + j)) & 1: v ^= sw_arrs[j]
    return v

def pack(a):
    return int.from_bytes(np.packbits(a, bitorder='little'), 'little')

def solve_min_aux(p_vecs, X_vecs, aux_vecs, target):
    """Check if target is deg-2 in (P, X, aux); if so, return (symplectic_aux_dim, forms, M, L)
    trying to minimize aux_dim via greedy subset elimination!"""
    base = p_vecs + X_vecs
    mb = len(base); ma = len(aux_vecs)
    b_pk = [pack(v) for v in base]
    a_pk = [pack(v) for v in aux_vecs]
    one = (1 << N) - 1
    free_cols = [one] + b_pk + [b_pk[i] & b_pk[j] for i in range(mb) for j in range(i+1, mb)]
    # Seed GF(2) basis with free columns (mm = 0 -> zero aux wires!)
    free_bas = {}
    for w in free_cols:
        while w:
            p = w.bit_length() - 1
            if p not in free_bas: free_bas[p] = (w, 0); break
            w ^= free_bas[p][0]
    tgt = pack(target)
    z = tgt
    while z:
        p = z.bit_length() - 1
        if p not in free_bas: break
        z ^= free_bas[p][0]
    if z == 0:
        return 0, [], []

    def try_subset(idxs):
        bas = dict(free_bas)
        meta = []
        def add_col(w, tag):
            ci = len(meta)
            meta.append(tag)
            mm = 1 << ci
            while w:
                p = w.bit_length() - 1
                if p not in bas: bas[p] = (w, mm); break
                a, b = bas[p]; w ^= a; mm ^= b
        for i in idxs:
            add_col(a_pk[i], ('lin', i, -1))
            for j in range(mb):
                add_col(a_pk[i] & b_pk[j], ('lin', i, j))
        for ii in range(len(idxs)):
            i = idxs[ii]
            for jj in range(ii + 1, len(idxs)):
                j = idxs[jj]
                add_col(a_pk[i] & a_pk[j], ('quad', i, j))
        sol = 0; z = tgt
        while z:
            p = z.bit_length() - 1
            if p not in bas: return None
            a, b = bas[p]; sol ^= b; z ^= a
        M = [0]*ma; L = {}
        tmp = sol
        while tmp:
            lsb = tmp & -tmp; ci = lsb.bit_length() - 1; tmp ^= lsb
            kind, i, j = meta[ci]
            if kind == 'quad':
                M[i] |= (1 << j); M[j] |= (1 << i)
            else:
                L[j] = L.get(j, 0) | (1 << i)
        forms = [r for r in M if r] + [v for v in L.values() if v]
        fb = gf2_basis(forms)
        return len(fb), sorted(fb.values()), [meta[ci] for ci in range(len(meta)) if (sol >> ci) & 1]

    res = try_subset(list(range(ma)))
    if res is None:
        return None, None, None
    # Greedily prune individual aux indices!
    cur = list(range(ma))
    best = res
    for i in list(cur):
        cand = [x for x in cur if x != i]
        r = try_subset(cand)
        if r is not None:
            cur = cand
            if r[0] <= best[0]:
                best = r
    return best[0], cur, best[1]

# 1. Inspect F_0_0 on U5 and ALL 1-AND U6 extensions!
rt_F00 = make_route(sols5[0], sols6[0], flip=True)
xs_s, sw_s = sym_diffs(rt_F00)
ed = run_lane(rt_F00, 0)
od = run_lane(rt_F00, 1)

print("\n=== F_0_0 EXACT MIN-AUX SCAN ===")
# Define scale spaces: (name, build_cost, basis_10_after_first_erase, p_list_after, first_wire_target_10)
# Wait: for U5, the 5 wires are P2, P4, P6, P8, q_odd = P3^5^7^9.
# For U6_7 (f0&f1&f2): 6 wires are P2, P4, P6, P7, P8, q_odd = P3^5^9.
# For U6_5 (f0&(f2^f12)): 6 wires are P2, P4, P5, P6, P8, q_odd = P3^7^9.
# For U6_3 (f0&(f1^f12)): 6 wires are P2, P3, P4, P6, P8, q_odd = P5^7^9.
# For U6_9 (f0&f3): 6 wires are P2, P4, P6, P8, P9, q_odd = P3^5^7.
# For U7_35 (U5 + [k==3] + [k==5]): 7 wires are P2, P3, P4, P5, P6, P8, P7^P9.
# For U7_57 (U5 + [k==5] + [k==7]): 7 wires are P2, P4, P5, P6, P7, P8, P3^P9.
# For U7_79 (U5 + [k==7] + [k==9]): 7 wires are P2, P4, P6, P7, P8, P9, P3^P5.
# For U7_59 (U5 + [k==5] + [k==9]): 7 wires are P2, P4, P5, P6, P8, P9, P3^P7.
# For U7_37 (U5 + [k==3] + [k==7]): 7 wires are P2, P3, P4, P6, P7, P8, P5^P9.
# For U7_39 (U5 + [k==3] + [k==9]): 7 wires are P2, P3, P4, P6, P8, P9, P5^P7.
# For U7_std (fusion36 U7: P2,4,5,6,7,8,9): 7 wires!
def xor_p(js):
    v = np.zeros(N, dtype=np.uint8)
    for j in js: v ^= P_bits[j]
    return v

configs = [
    ("U5 (1T): q_odd=3^5^7^9",   1.0, [1,2,4,6,8],     [3,5,7,9]),
    ("U6_7 (2T): q=3^5^9",       2.0, [1,2,4,6,7,8],   [3,5,9]),
    ("U6_5 (2T): q=3^7^9",       2.0, [1,2,4,5,6,8],   [3,7,9]),
    ("U6_3 (2T): q=5^7^9",       2.0, [1,2,3,4,6,8],   [5,7,9]),
    ("U6_9 (2T): q=3^5^7",       2.0, [1,2,4,6,8,9],   [3,5,7]),
    ("U6_9 (2T): erase P9 first",2.0, [1,2,4,6,8],     [9]),
    ("U7_std (3T): P9",          3.0, [1,2,4,5,6,7,8], [9]),
    ("U7_std (3T): P8",          3.0, [1,2,4,5,6,7],   [8]),
    ("U7_std (3T): P7",          3.0, [1,2,4,5,6],     [7]),
    ("U7_std (3T): P6",          3.0, [1,2,4,5],       [6]),
    ("U7_std (3T): P5",          3.0, [1,2,4],         [5]),
    ("U7_57 (3T): q=3^9",        3.0, [1,2,4,5,6,7,8], [3,9]),
    ("U7_35 (3T): q=7^9",        3.0, [1,2,3,4,5,6,8], [7,9]),
    ("U7_37 (3T): q=5^9",        3.0, [1,2,3,4,6,7,8], [5,9]),
    ("U7_79 (3T): q=3^5",        3.0, [1,2,4,6,7,8,9], [3,5]),
    ("U7_59 (3T): q=3^7",        3.0, [1,2,4,5,6,8,9], [3,7]),
    ("U7_39 (3T): q=5^7",        3.0, [1,2,3,4,6,8,9], [5,7]),
]

for cname, bcost, plist, tjs in configs:
    b10 = [one_10] + [P10[j] for j in plist]
    ns = erasable_subspace(xs_s, sw_s, b10)
    ve = [eval_combo(Xe, ed, m) for m in ns]
    vo = [eval_combo(Xo, od, m) for m in ns]
    dim, subset, forms = solve_min_aux([P_bits[j] for j in plist], X_list, ve + vo, xor_p(tjs))
    print(f"  {cname:28s}: erasable={len(ns)}e+{len(ns)}o -> min_aux_dim={dim}, pruned_subset={len(subset) if subset is not None else None}")

# Now ALSO check ALL 6x6 flipped U5 routes (F_i_j, F_i_j) for U6_7, U6_5, U6_3, U6_9, U5, and P8/P7/P6/P5/P4!
print(f"\n=== Scanning F_i_j routes ({min(6,len(sols5))}x{min(6,len(sols6))}) for U6_7, U6_5, U6_3, U5, and lower P_j ===")
for i5 in range(min(4, len(sols5))):
    for i6 in range(min(4, len(sols6))):
        rt = make_route(sols5[i5], sols6[i6], flip=True)
        xs_i, sw_i = sym_diffs(rt)
        edi = run_lane(rt, 0); odi = run_lane(rt, 1)
        hits = []
        for tag, plist, tjs in [
            ("U5:q",   [1,2,4,6,8],     [3,5,7,9]),
            ("U6_7:q", [1,2,4,6,7,8],   [3,5,9]),
            ("U6_7:8", [1,2,4,6,7],     [8]),
            ("U6_7:7", [1,2,4,6],       [7]),
            ("U6_5:q", [1,2,4,5,6,8],   [3,7,9]),
            ("U6_5:6", [1,2,4,5],       [6]),
            ("U6_3:q", [1,2,3,4,6,8],   [5,7,9]),
            ("U6_3:4", [1,2,3],         [4]),
            ("U7:9",   [1,2,4,5,6,7,8], [9]),
            ("U7:8",   [1,2,4,5,6,7],   [8]),
            ("U7:7",   [1,2,4,5,6],     [7]),
            ("U7:6",   [1,2,4,5],       [6]),
        ]:
            b10 = [one_10] + [P10[j] for j in plist]
            ns = erasable_subspace(xs_i, sw_i, b10)
            ve_ = [eval_combo(Xe, edi, m) for m in ns]
            vo_ = [eval_combo(Xo, odi, m) for m in ns]
            d, sub, _ = solve_min_aux([P_bits[j] for j in plist], X_list, ve_ + vo_, xor_p(tjs))
            if d is not None:
                hits.append(f"{tag}(d={d},s={len(sub)})")
        print(f"  F_{i5}_{i6}: {', '.join(hits)}")

print(f"\nDone in {time.time()-t0:.2f}s")
