"""Fast D=4 FULL CASCADE scan on:
  1. U5 (1.00 T!) on rev_all (D=4 for L=5 and L=6 -> many new routes! Needs ONLY 1 witness pair to beat 5.75 T!)
  2. U7_std (3.00 T!) on fus_r0 x fus_r1 with D=4 (needs P6, Q5, or P4 deg2 to beat 5.75 T!)
  3. U7_P9 (3.00 T!) mixing r0 (fus_m2, D=4!) with r1 (rev_all, D=4!) (needs >= 4 hits to beat 5.75 T!)
  4. U6_7 (2.00 T!) and U6_5 (2.00 T!) on rev_all with D=4!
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
U6_7   = [f0, f1, f2, f3, f1 & f2, f0 & f1 & f2]
U6_5   = [f0, f1, f2, f3, f1 & f2, f0 & (f2 ^ (f1 & f2))]
U7_std = [f0, f1, f2, f3, f0 & f1, f0 & f2, f1 & f2]
U7_P9  = [f0, f1, f2, f3, f0 & f1 & f2, f0 & f2, f1 & f2]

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

def solve_sub(L, reqs_by_k, D, max_sw, chks, max_sols=10, max_conf=8000):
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
            # Block the exact switch set (ignoring stage permutation) to get genuinely diverse topologies!
            used_edges = {(s, p) for s in range(D) for p in range(P_cnt) if y[s][p] in m}
            slv.add_clause([-y[s][p] for s, p in used_edges])
    return sols

# Fast dataset
rng = np.random.default_rng(77)
xs_list = [np.arange(1, 256, dtype=np.int64)]
for k in range(0, 7):
    lo = 1 << (20 - 2*k); hi = min(3133453, 1 << (22 - 2*k))
    xs_list.append(rng.integers(lo, hi, size=400, dtype=np.int64))
xs = np.unique(np.concatenate(xs_list))
N = len(xs)
ki = np.array([9 if xv <= 15 else (22 - int(xv).bit_length()) // 2 for xv in xs], dtype=np.int64)
Xin = np.array([((xs << (2*ki)) >> b) & 1 for b in range(22)], dtype=np.uint8)
Xout = np.array([(xs >> b) & 1 for b in range(22)], dtype=np.uint8)
pack = lambda a: int.from_bytes(np.packbits(a, bitorder='little'), 'little')
Pb_pk = {j: pack((ki >= j).astype(np.uint8)) for j in range(1, 10)}
Xout_pk = [pack(Xout[b]) for b in range(22)]
one_pk = (1 << N) - 1

def run_lane_pk(rt, lane):
    cur = Xin.copy()
    diffs = []
    for i in range(len(rt)-1, -1, -1):
        a, b, m = rt[i]
        c = ((m >> ki) & 1).astype(np.uint8)
        ya, yb = 2*a + lane, 2*b + lane
        d = c & (cur[ya] ^ cur[yb])
        diffs.append((i, pack(d)))
        cur[ya] ^= d; cur[yb] ^= d
    diffs.sort()
    return [p for _, p in diffs]

def sym_enc(rt, lane):
    sw_sym = [[0]*10 for _ in range(len(rt))]
    for k in range(10):
        st = [0]*k + [1 << i for i in range(11 - k)]
        for i in range(len(rt)-1, -1, -1):
            a, b, m = rt[i]
            if (m >> k) & 1:
                sw_sym[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
    x_sym = [[(1 << p) if p < 11 - k else 0 for k in range(10)] for p in range(11)]
    active = 0
    for k in range(10):
        for b in range(22):
            if (b // 2) < 11 - k: active |= (1 << (22*k + b))
    def enc(cols):
        out = []
        for col in cols:
            v = 0
            for k in range(10):
                for p in range(11):
                    if (col[k] >> p) & 1: v |= (1 << (22*k + 2*p + lane))
            out.append(v & active)
        return out
    return enc(x_sym), enc(sw_sym), active

def cascade_masks(X_enc, SW_enc, active, b10_list):
    def mul_p(p10, v):
        res = 0
        for k in range(10):
            if (p10 >> k) & 1: res |= (v & (0x3FFFFF << (22*k)))
        return res & active
    S_vecs = []; S_piv = {}; target_piv = {}
    def add_t(v):
        while v:
            p = v.bit_length() - 1
            if p not in target_piv: target_piv[p] = v; return
            v ^= target_piv[p]
    for w in X_enc:
        for p10 in b10_list: add_t(mul_p(p10, w))
    n = len(SW_enc)
    for depth in range(8):
        keys = sorted(target_piv.keys(), reverse=True)
        rems = []
        for w in SW_enc:
            v = w
            for p in keys:
                if (v >> p) & 1: v ^= target_piv[p]
            rems.append(v)
        piv = {}; new_masks = []
        for i, r in enumerate(rems):
            x = r; mm = 1 << i
            while x:
                p = x.bit_length() - 1
                if p not in piv: piv[p] = (x, mm); break
                a, b = piv[p]; x ^= a; mm ^= b
            else: new_masks.append(mm)
        added = 0
        for mm in new_masks:
            v = 0
            for i in range(n):
                if (mm >> i) & 1: v ^= SW_enc[i]
            t = v
            while t:
                p = t.bit_length() - 1
                if p not in S_piv:
                    S_piv[p] = t; S_vecs.append(mm)
                    for p10 in b10_list: add_t(mul_p(p10, v))
                    added += 1; break
                t ^= S_piv[p]
        if added == 0: break
    return S_vecs

def deg2_check_pk(p_pks, sw_pks, s_masks, tgt_pk):
    aux_pks = []
    for mm in s_masks:
        v = 0; tmp = mm
        while tmp:
            lsb = tmp & -tmp; i = lsb.bit_length() - 1; tmp ^= lsb
            v ^= sw_pks[i]
        aux_pks.append(v)
    base = p_pks + Xout_pk + aux_pks
    m = len(base)
    bas = {}
    def add(w):
        while w:
            p = w.bit_length() - 1
            if p not in bas: bas[p] = w; return
            w ^= bas[p]
    add(one_pk)
    for w in base: add(w)
    for i in range(m):
        bi = base[i]
        for j in range(i+1, m): add(bi & base[j])
    z = tgt_pk
    while z:
        p = z.bit_length() - 1
        if p not in bas: return False
        z ^= bas[p]
    return True

def build_rt(m2, s5, s6, flip=False, m2_last=False):
    if not m2_last:
        rt = list(m2) + [(2*a+1, 2*b+1, m) for _,a,b,m in s5] + [(2*a, 2*b, m) for _,a,b,m in s6]
    else:
        rt = [(2*a+1, 2*b+1, m) for _,a,b,m in s5] + [(2*a, 2*b, m) for _,a,b,m in s6] + list(m2)
    return [(10 - b, 10 - a, m) for a, b, m in reversed(rt)] if flip else rt

# 1. U5 (1.00 T!) on rev_all with D=4!
m2_rev = [(0,9,f0),(2,7,f0),(4,5,f0),(6,3,f0),(8,1,f0)]
r6_r = {}; r5_r = {}
for k in range(1, 10):
    st = list(range(11 - k)) + [None] * k
    for a, b, m in m2_rev:
        if (m >> k) & 1: st[a], st[b] = st[b], st[a]
    r6_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
    r5_r[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]

_, chk5 = dual_checks(U5)
s5_u5 = solve_sub(5, r5_r, 4, 5, chk5, max_sols=6)
s6_u5 = solve_sub(6, r6_r, 4, 7, chk5, max_sols=10)
print(f"1. U5 rev_all (D=4): {len(s5_u5)} L=5, {len(s6_u5)} L=6 sols ({time.time()-t0:.2f}s)")
# Quick scan: does ANY flipped U5 D=4 route hit P7, P5, P3, P8, P6, P4, or P2 in cascade?!
u5_wins = []
for i in range(min(4, len(s5_u5))):
    for j in range(min(8, len(s6_u5))):
        rt = build_rt(m2_rev, s5_u5[i], s6_u5[j], True)
        xe, swe, act = sym_enc(rt, 0); xo, swo, _ = sym_enc(rt, 1)
        ed = run_lane_pk(rt, 0); od = run_lane_pk(rt, 1)
        hits = []
        for nm, plist, tpk in [
            ("q_odd", [1,2,4,6,8], Pb_pk[3]^Pb_pk[5]^Pb_pk[7]^Pb_pk[9]),
            ("P8",    [1,2,4,6],   Pb_pk[8]),
            ("P7",    [1,2,4,6],   Pb_pk[7]),
            ("P6",    [1,2,4],     Pb_pk[6]),
            ("P5",    [1,2,4],     Pb_pk[5]),
            ("P4",    [1,2],       Pb_pk[4]),
            ("P3",    [1,2],       Pb_pk[3]),
        ]:
            sm = cascade_masks(xe + xo, swe + swo, act, [one_10] + [P10[k] for k in plist])
            if deg2_check_pk([Pb_pk[k] for k in plist], ed + od, sm, tpk):
                hits.append(nm)
        if len(hits) >= 2:
            u5_wins.append((len(hits), f"F_{i}_{j}", hits))
print(f"   U5 D=4 hits >=2: {u5_wins[:10]}")

# 2. U7_std (3.00 T!) on fus_r0 x fus_r1 with D=4!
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
m2_r0 = [(0,7,f0),(2,5,f0),(4,3,f0),(6,1,f0),(8,9,f0^(f0&f2))]
r6_0 = {}; r5_0 = {}
for k in range(1, 10):
    st = list(range(11 - k)) + [None] * k
    for a, b, m in m2_r0:
        if (m >> k) & 1: st[a], st[b] = st[b], st[a]
    r6_0[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 0]
    r5_0[k] = [(p // 2, (v + k) // 2) for p, v in enumerate(st) if v is not None and p % 2 == 1]

m2_r1 = [(2,1,f0^(f0&f2)), (4,5,f0^(f1&f2)), (6,9,f0), (8,7,f0), (10,3,f0)]
r6_1 = {}; r5_1 = {}
for k in range(1, 10):
    tgt = [None]*k + list(range(11 - k))
    for a, b, m in reversed(m2_r1):
        if (m >> k) & 1: tgt[a], tgt[b] = tgt[b], tgt[a]
    pos_tgt = {v: p for p, v in enumerate(tgt) if v is not None}
    r5_1[k] = [(p // 2, pos_tgt[p] // 2) for p in range(1, 11 - k, 2)]
    r6_1[k] = [(p // 2, pos_tgt[p] // 2) for p in range(0, 11 - k, 2)]

_, chk7s = dual_checks(U7_std)
s5_0 = solve_sub(5, r5_0, 4, 5, chk7s, max_sols=4)
s6_0 = solve_sub(6, r6_0, 4, 7, chk7s, max_sols=6)
s5_1 = solve_sub(5, r5_1, 4, 5, chk7s, max_sols=4)
s6_1 = solve_sub(6, r6_1, 4, 7, chk7s, max_sols=6)
print(f"2. U7_std (D=4): r0=({len(s5_0)}x{len(s6_0)}), r1=({len(s5_1)}x{len(s6_1)}) ({time.time()-t0:.2f}s)")

r0_p = [("fus_r0", fus_r0)] + [(f"r0_{i}_{j}", build_rt(m2_r0, s5_0[i], s6_0[j], False)) for i in range(min(2,len(s5_0))) for j in range(min(4,len(s6_0)))]
r1_p = [("fus_r1", fus_r1)] + [(f"r1_{i}_{j}", build_rt(m2_r1, s5_1[i], s6_1[j], False, m2_last=True)) for i in range(min(2,len(s5_1))) for j in range(min(4,len(s6_1)))]
r0_pre = [(nm, sym_enc(rt, 0), run_lane_pk(rt, 0)) for nm, rt in r0_p]
r1_pre = [(nm, sym_enc(rt, 1), run_lane_pk(rt, 1)) for nm, rt in r1_p]
Q5_10 = P10[5]^P10[3]; Q7_10 = P10[7]^P10[3]; Q9_10 = P10[9]^P10[3]
Q5_pk = Pb_pk[5]^Pb_pk[3]; Q7_pk = Pb_pk[7]^Pb_pk[3]; Q9_pk = Pb_pk[9]^Pb_pk[3]

wins7 = []
for n1, (xe1, swe1, act), ed1 in r0_pre:
    for n2, (xo2, swo2, _), od2 in r1_pre:
        hits = []
        for nm, b10, ppks, tpk in [
            ("P6", [one_10,P10[1],P10[2],P10[4],Q5_10], [Pb_pk[1],Pb_pk[2],Pb_pk[4],Q5_pk], Pb_pk[6]),
            ("Q5", [one_10,P10[1],P10[2],P10[4]],       [Pb_pk[1],Pb_pk[2],Pb_pk[4]],       Q5_pk),
            ("P4", [one_10,P10[1],P10[2]],              [Pb_pk[1],Pb_pk[2]],                Pb_pk[4]),
            ("P3", [one_10,P10[1],P10[2]],              [Pb_pk[1],Pb_pk[2]],                Pb_pk[3]),
        ]:
            sm = cascade_masks(xe1 + xo2, swe1 + swo2, act, b10)
            if deg2_check_pk(ppks, ed1 + od2, sm, tpk): hits.append(nm)
        if any(x in hits for x in ("P6", "Q5", "P4")):
            for nm, b10, ppks, tpk in [
                ("Q9", [one_10,P10[1],P10[2],P10[4],Q5_10,P10[6],Q7_10,P10[8]], [Pb_pk[1],Pb_pk[2],Pb_pk[4],Q5_pk,Pb_pk[6],Q7_pk,Pb_pk[8]], Q9_pk),
                ("P8", [one_10,P10[1],P10[2],P10[4],Q5_10,P10[6],Q7_10],        [Pb_pk[1],Pb_pk[2],Pb_pk[4],Q5_pk,Pb_pk[6],Q7_pk],        Pb_pk[8]),
                ("Q7", [one_10,P10[1],P10[2],P10[4],Q5_10,P10[6]],              [Pb_pk[1],Pb_pk[2],Pb_pk[4],Q5_pk,Pb_pk[6]],              Q7_pk),
            ]:
                sm = cascade_masks(xe1 + xo2, swe1 + swo2, act, b10)
                if deg2_check_pk(ppks, ed1 + od2, sm, tpk): hits.append(nm)
            wins7.append((len(hits), n1, n2, hits))
wins7.sort(reverse=True)
print(f"   U7_std D=4 hitting P6/Q5/P4: {len(wins7)}; top 8: {wins7[:8]}")

# 3. U7_P9 (3.00 T!) mixing r0 (fus_m2, D=4) with r1 (rev_all F, D=4)!
_, chk_p9 = dual_checks(U7_P9)
s5_p9_0 = solve_sub(5, r5_0, 4, 5, chk_p9, max_sols=4)
s6_p9_0 = solve_sub(6, r6_0, 4, 7, chk_p9, max_sols=4)
s5_p9_r = solve_sub(5, r5_r, 4, 5, chk_p9, max_sols=4)
s6_p9_r = solve_sub(6, r6_r, 4, 7, chk_p9, max_sols=4)
print(f"3. U7_P9 (D=4): fus_m2=({len(s5_p9_0)}x{len(s6_p9_0)}), rev_all=({len(s5_p9_r)}x{len(s6_p9_r)}) ({time.time()-t0:.2f}s)")
p9_e = [(f"m0_{i}_{j}", build_rt(m2_r0, s5_p9_0[i], s6_p9_0[j], False)) for i in range(min(2,len(s5_p9_0))) for j in range(min(3,len(s6_p9_0)))]
p9_e += [(f"rF_{i}_{j}", build_rt(m2_rev, s5_p9_r[i], s6_p9_r[j], True)) for i in range(min(2,len(s5_p9_r))) for j in range(min(3,len(s6_p9_r)))]
p9_o = [(f"mF_{i}_{j}", build_rt(m2_r0, s5_p9_0[i], s6_p9_0[j], True)) for i in range(min(2,len(s5_p9_0))) for j in range(min(3,len(s6_p9_0)))]
p9_o += [(f"rF_{i}_{j}", build_rt(m2_rev, s5_p9_r[i], s6_p9_r[j], True)) for i in range(min(2,len(s5_p9_r))) for j in range(min(3,len(s6_p9_r)))]
p9e_pre = [(nm, sym_enc(rt, 0), run_lane_pk(rt, 0)) for nm, rt in p9_e]
p9o_pre = [(nm, sym_enc(rt, 1), run_lane_pk(rt, 1)) for nm, rt in p9_o]
Q3_10 = P10[3]^P10[9]; Q3_pk = Pb_pk[3]^Pb_pk[9]
wins_p9 = []
for n1, (xe1, swe1, act), ed1 in p9e_pre:
    for n2, (xo2, swo2, _), od2 in p9o_pre:
        hits = []
        for nm, b10, ppks, tpk in [
            ("P9", [one_10,P10[1],P10[2],Q3_10,P10[4],P10[5],P10[6],P10[7],P10[8]], [Pb_pk[1],Pb_pk[2],Q3_pk,Pb_pk[4],Pb_pk[5],Pb_pk[6],Pb_pk[7],Pb_pk[8]], Pb_pk[9]),
            ("P8", [one_10,P10[1],P10[2],Q3_10,P10[4],P10[5],P10[6],P10[7]],        [Pb_pk[1],Pb_pk[2],Q3_pk,Pb_pk[4],Pb_pk[5],Pb_pk[6],Pb_pk[7]],        Pb_pk[8]),
            ("P7", [one_10,P10[1],P10[2],Q3_10,P10[4],P10[5],P10[6]],               [Pb_pk[1],Pb_pk[2],Q3_pk,Pb_pk[4],Pb_pk[5],Pb_pk[6]],               Pb_pk[7]),
            ("P6", [one_10,P10[1],P10[2],Q3_10,P10[4],P10[5]],                      [Pb_pk[1],Pb_pk[2],Q3_pk,Pb_pk[4],Pb_pk[5]],                      Pb_pk[6]),
            ("P5", [one_10,P10[1],P10[2],Q3_10,P10[4]],                             [Pb_pk[1],Pb_pk[2],Q3_pk,Pb_pk[4]],                             Pb_pk[5]),
            ("Q3", [one_10,P10[1],P10[2],P10[4],P10[5],P10[6],P10[7],P10[8]],       [Pb_pk[1],Pb_pk[2],Pb_pk[4],Pb_pk[5],Pb_pk[6],Pb_pk[7],Pb_pk[8]],           Q3_pk),
        ]:
            sm = cascade_masks(xe1 + xo2, swe1 + swo2, act, b10)
            if deg2_check_pk(ppks, ed1 + od2, sm, tpk): hits.append(nm)
        if len(hits) >= 4:
            wins_p9.append((len(hits), n1, n2, hits))
wins_p9.sort(reverse=True)
print(f"   U7_P9 D=4 >=4 hits: {len(wins_p9)}; top 8: {wins_p9[:8]}")
print(f"Total time: {time.time()-t0:.2f}s")
