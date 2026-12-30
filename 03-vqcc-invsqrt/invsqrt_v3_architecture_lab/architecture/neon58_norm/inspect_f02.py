"""Inspect the EXACT 2-aux-wire solution of F_0_2 for U5 (q_odd = P3^P5^P7^P9),
AND check exact symbolic repair costs for ALL remaining wires P8, P6, P4, P2 (and U6/U7 variants)!"""
import time
import numpy as np
from scan_u5_u6_hmr import sols5, sols6, make_route, sym_diffs, erasable_subspace, P10, one_10, U5_10, f10, gf2_basis, solve_min_aux
from verify_exact_deg2 import xs_tr, ki_tr, Xin_tr, Xout_tr, P_tr, xs_te, ki_te, Xin_te, Xout_te, P_te, N_tr, N_te, run_lane_ds, eval_combo_ds, pack

rt = make_route(sols5[0], sols6[2], flip=True)
print("=== F_0_2 route (17 switches, ALL in U5!) ===")
U5_names = ['f0', 'f1', 'f2', 'f3', 'f12']
def u5_inds(m):
    # express 10-bit mask m in U5_10
    for bits in range(32):
        v = 0
        for j in range(5):
            if (bits >> j) & 1: v ^= U5_10[j]
        if v == m:
            return [j for j in range(5) if (bits >> j) & 1]
    raise ValueError(f"Not in U5: {m:010b}")

for i, (a, b, m) in enumerate(rt):
    print(f"  sw[{i:2d}]: ({a:2d}, {b:2d}) mask={m:010b} U5={u5_inds(m)}")

xs_s, sw_s = sym_diffs(rt)
ed_tr = run_lane_ds(rt, 0, Xin_tr, ki_tr)
od_tr = run_lane_ds(rt, 1, Xin_tr, ki_tr)
ed_te = run_lane_ds(rt, 0, Xin_te, ki_te)
od_te = run_lane_ds(rt, 1, Xin_te, ki_te)

b10_u5 = [one_10, P10[1], P10[2], P10[4], P10[6], P10[8]]
ns = erasable_subspace(xs_s, sw_s, b10_u5)
print(f"\n=== F_0_2 erasable combos under P[1,2,4,6,8]: dim={len(ns)} per lane ===")
for idx, m28 in enumerate(ns):
    sws = [j for j in range(17) if (m28 >> (11 + j)) & 1]
    xs_u = [j for j in range(11) if (m28 >> j) & 1]
    sym = [0]*10
    for j in xs_u:
        for k in range(10): sym[k] ^= xs_s[j][k]
    for j in sws:
        for k in range(10): sym[k] ^= sw_s[j][k]
    bits_by_k = {k: [b for b in range(11) if (sym[k] >> b) & 1] for k in range(10) if sym[k]}
    print(f"  v{idx}: x={xs_u} sw={sws} -> {bits_by_k}")

ve_tr = [eval_combo_ds(Xout_tr, 0, ed_tr, m, N_tr) for m in ns]
vo_tr = [eval_combo_ds(Xout_tr, 1, od_tr, m, N_tr) for m in ns]
ve_te = [eval_combo_ds(Xout_te, 0, ed_te, m, N_te) for m in ns]
vo_te = [eval_combo_ds(Xout_te, 1, od_te, m, N_te) for m in ns]
anames = [f"ae{i}" for i in range(len(ns))] + [f"ao{i}" for i in range(len(ns))]

# Run exact min_aux on TRAIN (N=7761) and print the exact 2 linear forms AND verify on TEST (N=12225)!
def find_exact_min_aux(plist, tjs):
    p_tr = [P_tr[j] for j in plist]
    X_tr = [Xout_tr[b] for b in range(22)]
    base_tr = p_tr + X_tr
    bnames = [f"P{j}" for j in plist] + [f"x{b}" for b in range(22)]
    aux_tr = ve_tr + vo_tr
    tgt_tr = np.zeros(N_tr, dtype=np.uint8)
    for j in tjs: tgt_tr ^= P_tr[j]
    mb, ma = len(base_tr), len(aux_tr)
    b_pk = [pack(v) for v in base_tr]
    a_pk = [pack(v) for v in aux_tr]
    one_tr = (1 << N_tr) - 1
    free_cols = [one_tr] + b_pk + [b_pk[i] & b_pk[j] for i in range(mb) for j in range(i+1, mb)]
    free_bas = {}
    for w in free_cols:
        while w:
            p = w.bit_length() - 1
            if p not in free_bas: free_bas[p] = (w, 0); break
            w ^= free_bas[p][0]
    def try_sub(idxs):
        bas = dict(free_bas); meta = []
        def add_c(w, tag):
            ci = len(meta); meta.append(tag); mm = 1 << ci
            while w:
                p = w.bit_length() - 1
                if p not in bas: bas[p] = (w, mm); break
                a, b = bas[p]; w ^= a; mm ^= b
        for i in idxs:
            add_c(a_pk[i], ('lin', i, -1))
            for j in range(mb): add_c(a_pk[i] & b_pk[j], ('lin', i, j))
        for ii in range(len(idxs)):
            i = idxs[ii]
            for jj in range(ii+1, len(idxs)):
                j = idxs[jj]
                add_c(a_pk[i] & a_pk[j], ('quad', i, j))
        sol = 0; z = pack(tgt_tr)
        while z:
            p = z.bit_length() - 1
            if p not in bas: return None
            a, b = bas[p]; sol ^= b; z ^= a
        M = [0]*ma; L = {}
        tmp = sol
        while tmp:
            lsb = tmp & -tmp; ci = lsb.bit_length() - 1; tmp ^= lsb
            kind, i, j = meta[ci]
            if kind == 'quad': M[i] |= (1 << j); M[j] |= (1 << i)
            else: L[j] = L.get(j, 0) | (1 << i)
        forms = [r for r in M if r] + [v for v in L.values() if v]
        fb = gf2_basis(forms)
        return len(fb), sorted(fb.values()), [meta[ci] for ci in range(len(meta)) if (sol >> ci) & 1]
    res = try_sub(list(range(ma)))
    if res is None: return None
    cur = list(range(ma))
    best = res
    for i in list(cur):
        cand = [x for x in cur if x != i]
        r = try_sub(cand)
        if r is not None:
            cur = cand
            if r[0] <= best[0]: best = r
    return best

res = find_exact_min_aux([1,2,4,6,8], [3,5,7,9])
print(f"\n=== F_0_2 U5 q_odd = P3^P5^P7^P9: min_aux_dim = {res[0]} ===")
for fi, fm in enumerate(res[1]):
    parts = [anames[k] for k in range(len(anames)) if (fm >> k) & 1]
    print(f"  AUX_{fi} = {' ^ '.join(parts)}")
print("  aux terms:", res[2])

# Now build those EXACT 2 wires A0, A1, check their symbolic values on every class k=0..9,
# AND verify q_odd = deg2(P1,2,4,6,8, X, A0, A1) on N_test=12225!!
A_tr = []; A_te = []
for fi, fm in enumerate(res[1]):
    vtr = np.zeros(N_tr, dtype=np.uint8)
    vte = np.zeros(N_te, dtype=np.uint8)
    for k in range(len(anames)):
        if (fm >> k) & 1:
            vtr ^= (ve_tr + vo_tr)[k]
            vte ^= (ve_te + vo_te)[k]
    A_tr.append(vtr); A_te.append(vte)

# Print exact symbolic content of A0, A1 (even + odd bits per k=0..9)!
for fi, fm in enumerate(res[1]):
    sym_e = [0]*10; sym_o = [0]*10
    for idx in range(len(ns)):
        m28 = ns[idx]
        if (fm >> idx) & 1:
            for j in range(11):
                if (m28 >> j) & 1:
                    for k in range(10): sym_e[k] ^= xs_s[j][k]
            for j in range(17):
                if (m28 >> (11+j)) & 1:
                    for k in range(10): sym_e[k] ^= sw_s[j][k]
        if (fm >> (len(ns) + idx)) & 1:
            for j in range(11):
                if (m28 >> j) & 1:
                    for k in range(10): sym_o[k] ^= xs_s[j][k]
            for j in range(17):
                if (m28 >> (11+j)) & 1:
                    for k in range(10): sym_o[k] ^= sw_s[j][k]
    print(f"\n  Symbolic AUX_{fi}:")
    for k in range(10):
        eb = [2*b for b in range(11) if (sym_e[k] >> b) & 1]
        ob = [2*b+1 for b in range(11) if (sym_o[k] >> b) & 1]
        if eb or ob:
            print(f"    k={k}: X{sorted(eb+ob)}")

# Verify q_odd AND check if A0, A1 ALSO solve P7, P5, P3 as rank-1 products!
def check_formula(bvecs_tr, bvecs_te, bnames, tgt_tr, tgt_te, label):
    mb = len(bvecs_tr)
    bpk = [pack(v) for v in bvecs_tr]
    one = (1 << N_tr) - 1
    cols = [one] + bpk + [bpk[i] & bpk[j] for i in range(mb) for j in range(i+1, mb)]
    names = ["1"] + bnames + [f"{bnames[i]}*{bnames[j]}" for i in range(mb) for j in range(i+1, mb)]
    bas = {}
    for ci, w in enumerate(cols):
        mm = 1 << ci
        while w:
            p = w.bit_length() - 1
            if p not in bas: bas[p] = (w, mm); break
            a, b = bas[p]; w ^= a; mm ^= b
    sol = 0; z = pack(tgt_tr)
    while z:
        p = z.bit_length() - 1
        if p not in bas:
            print(f"  {label}: NO")
            return None
        a, b = bas[p]; sol ^= b; z ^= a
    terms = [names[ci] for ci in range(len(names)) if (sol >> ci) & 1]
    # Check on test
    pred = np.zeros(N_te, dtype=np.uint8)
    bmap = {nm: v for nm, v in zip(bnames, bvecs_te)}
    for t in terms:
        if t == "1": pred ^= 1
        elif "*" in t:
            a, b = t.split("*"); pred ^= (bmap[a] & bmap[b])
        else:
            pred ^= bmap[t]
    errs = int(np.sum(pred != tgt_te))
    print(f"  {label}: {'EXACT PASS!' if errs==0 else f'ERR {errs}'} ({len(terms)} terms): {' ^ '.join(terms)}")
    return terms

print("\n=== Explicit deg-2 formulas using ONLY the 2 aux wires AUX_0, AUX_1 ===")
b_tr = [P_tr[j] for j in (1,2,4,6,8)] + [Xout_tr[b] for b in range(22)] + A_tr
b_te = [P_te[j] for j in (1,2,4,6,8)] + [Xout_te[b] for b in range(22)] + A_te
bn = [f"P{j}" for j in (1,2,4,6,8)] + [f"x{b}" for b in range(22)] + [f"A{i}" for i in range(len(A_tr))]
check_formula(b_tr, b_te, bn, P_tr[3]^P_tr[5]^P_tr[7]^P_tr[9], P_te[3]^P_te[5]^P_te[7]^P_te[9], "q_odd")

# Also check if A0, A1 are deg-2 erasable under SMALLER P sets!
for fi in range(len(A_tr)):
    for plist in ([1,2,4,6,8], [1,2,4,6], [1,2,4], [1,2], [1]):
        bt = [P_tr[j] for j in plist] + [Xout_tr[b] for b in range(22)]
        be = [P_te[j] for j in plist] + [Xout_te[b] for b in range(22)]
        bn2 = [f"P{j}" for j in plist] + [f"x{b}" for b in range(22)]
        check_formula(bt, be, bn2, A_tr[fi], A_te[fi], f"erase A{fi} @ P{plist}")
