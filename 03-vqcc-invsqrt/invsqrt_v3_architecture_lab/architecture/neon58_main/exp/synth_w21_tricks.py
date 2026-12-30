# SPDX-License-Identifier: Apache-2.0
"""Test Trick 1 (H0/H1), Trick 2 (exact formulas of Q10/Q01/Q11/O000/O001),
and Trick 3 (f0(v) ^ f1(v)&w20 with shared hidden ANDs!) for w21(v0..6, w20)."""
import sys, itertools, time, random
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))
from exp.synth_w21 import get_expanded_prefix, truth_table, bitvecs, gf2_quad_check, minimize_symp_rank
from exp.synth_w21_fast import find_best_hidden_quad, eval_aff

v, u, R, S = get_expanded_prefix()
vbits = [(v >> i) & 1 for i in range(7)]
pts, y = truth_table(vbits + [S[11]], S[12])
tab = {(int(z) & 127, (int(z) >> 7) & 1): int(yi) for z, yi in zip(pts, y)}

# 1. Print exact formula of Q10, Q01^Q10, Q11, O000, O001!
def fmt_mask(m, names):
    t = []
    if m & 1: t.append("1")
    for j, nm in enumerate(names):
        if (m >> (j + 1)) & 1: t.append(nm)
    return "^".join(t) if t else "0"

def fmt_quad(bsol, dd, pairs, names):
    t = []
    if bsol & 1: t.append("1")
    for i in range(dd):
        if (bsol >> (1 + i)) & 1: t.append(names[i])
    for idx, (i, j) in enumerate(pairs):
        if (bsol >> (1 + dd + idx)) & 1: t.append(f"{names[i]}*{names[j]}")
    return " ^ ".join(t) if t else "0"

print("=== 1. Exact formulas of f1(v) (63 care pts) and f0(v) (94 care pts) on v0..6 ===")
f1_pts, f1_y = [], []
f0_pts, f0_y = [], []
for vi in range(128):
    if (vi, 0) in tab and (vi, 1) in tab:
        f1_pts.append(vi); f1_y.append(tab[(vi, 0)] ^ tab[(vi, 1)])
        f0_pts.append(vi); f0_y.append(tab[(vi, 0)])
    elif (vi, 0) in tab:
        f0_pts.append(vi); f0_y.append(tab[(vi, 0)])
f1_pts, f1_y = np.array(f1_pts), np.array(f1_y)
f0_pts, f0_y = np.array(f0_pts), np.array(f0_y)

res_f1 = find_best_hidden_quad("f1", f1_pts, f1_y, 7, max_hidden=2, trials=2500, seed=1)
print("f1(v) (63 pts):", (res_f1[0], f"hidden={res_f1[1]}, rank={res_f1[2]}") if res_f1 else "None")
res_f0 = find_best_hidden_quad("f0", f0_pts, f0_y, 7, max_hidden=2, trials=2500, seed=1)
print("f0(v) (94 pts):", (res_f0[0], f"hidden={res_f0[1]}, rank={res_f0[2]}") if res_f0 else "None")

# Also check if we fix f1(v) first (from res_f1), then f0(v) is ALSO fixed on the 34 coupled points!
if res_f1:
    # Evaluate res_f1 on all v=0..127!
    _, h1_cnt, r1, g1_list, bsol1, dd1, pairs1 = res_f1
    def eval_circuit(gates, bsol, dd, pairs, n, z):
        ws = [(z >> i) & 1 for i in range(n)]
        for ma, mb in gates:
            va = ma & 1
            for j in range(len(ws)):
                if (ma >> (j + 1)) & 1: va ^= ws[j]
            vb = mb & 1
            for j in range(len(ws)):
                if (mb >> (j + 1)) & 1: vb ^= ws[j]
            ws.append(va & vb)
        out = bsol & 1
        for i in range(dd):
            if (bsol >> (1 + i)) & 1: out ^= ws[i]
        for idx, (i, j) in enumerate(pairs):
            if (bsol >> (1 + dd + idx)) & 1: out ^= ws[i] & ws[j]
        return out, ws
    f1_all = [eval_circuit(g1_list, bsol1, dd1, pairs1, 7, vi)[0] for vi in range(128)]
    # Check f1_all matches f1_pts
    for vi, yi in zip(f1_pts, f1_y):
        assert f1_all[vi] == yi
    # Now f0_full(v) is uniquely defined on ALL 128 values of v!
    f0_full_pts = np.arange(128, dtype=np.int64)
    f0_full_y = np.array([tab[(vi, 0)] if (vi, 0) in tab else (tab[(vi, 1)] ^ f1_all[vi]) for vi in range(128)], dtype=np.int64)
    # Check f0_full given f1's hidden ANDs!
    o7, x7, yt0 = bitvecs(f0_full_pts, f0_full_y, 7)
    # Append g1_list hidden ANDs and f1_all itself!
    ws_ext = list(x7)
    for ma, mb in g1_list:
        ws_ext.append(eval_aff(o7, ws_ext, ma) & eval_aff(o7, ws_ext, mb))
    f1_bv = sum(f1_all[vi] << vi for vi in range(128))
    ws_ext.append(f1_bv)
    ok0, sol0, _ = gf2_quad_check(o7, ws_ext, yt0)
    print(f"f0_full quadratic given f1's hidden ANDs + f1? {ok0}")

print("\n=== 2. Check H1 (v6=1) directly as Q10 ^ v5*(Q11^Q10), and print Q10, Q01^Q10, Q11, O000, O001 ===")
qnames6 = ["v0", "v1", "v2", "v3", "v4", "w20"]
qnames5 = ["v0", "v1", "v2", "v3", "w20"]
quad_data = {}
for q in range(4):
    spts, sy = [], []
    for (vi, a), val in sorted(tab.items()):
        if (vi >> 5) == q:
            spts.append((vi & 31) | (a << 5)); sy.append(val)
    quad_data[q] = (np.array(spts), np.array(sy))

res10 = find_best_hidden_quad("Q10", quad_data[2][0], quad_data[2][1], 6, max_hidden=0)
print("Q10 formula:", fmt_quad(res10[4], res10[5], res10[6], qnames6))

# Check H1 (v6=1) using Q10_poly subtracted!
# On v6=1: when v5=0, w21 ^ Q10_poly = 0; when v5=1, w21 ^ Q10_poly = Q11 ^ Q10_poly!
# So H1 = Q10_poly ^ (v5 & (Q11 ^ Q10_poly))!
# Wait: check if Q11 ^ Q10_poly has a 2 T circuit (hidden=1, rank=1) with more trials!
_, _, _, _, bsol10, dd10, pairs10 = res10
def eval_q10(z6):
    out = bsol10 & 1
    for i in range(dd10):
        if (bsol10 >> (1 + i)) & 1: out ^= (z6 >> i) & 1
    for idx, (i, j) in enumerate(pairs10):
        if (bsol10 >> (1 + dd10 + idx)) & 1: out ^= ((z6 >> i) & 1) & ((z6 >> j) & 1)
    return out

for q in (1, 3):
    spts, sy = quad_data[q]
    dy = np.array([int(sy[i]) ^ eval_q10(int(spts[i])) for i in range(len(spts))], dtype=np.int64)
    res = find_best_hidden_quad(f"Q{q:02b}^Q10", spts, dy, 6, max_hidden=1, trials=4000, seed=9)
    print(f"Q{q:02b}^Q10:", (res[0], f"hidden={res[1]}, rank={res[2]}") if res else "None")

# Check H0 = w21 on v6=0, minus Q10_poly!
# On v6=0: v5=1 -> Q01^Q10 (2 T: hidden=1, rank=1!); v5=0 -> Q00^Q10!
# Check Q00 (raw) and Q00^Q10 as O000 ^ v4*(O000^O001)!
o_data = {}
for o in range(8):
    spts, sy = [], []
    for (vi, a), val in sorted(tab.items()):
        if (vi >> 4) == o:
            spts.append((vi & 15) | (a << 4)); sy.append(val)
    o_data[o] = (np.array(spts), np.array(sy))

# Check O000 and O001 raw!
res_o0 = find_best_hidden_quad("O000", o_data[0][0], o_data[0][1], 5, max_hidden=1, trials=2000)
res_o1 = find_best_hidden_quad("O001", o_data[1][0], o_data[1][1], 5, max_hidden=1, trials=2000)
print("O000 raw:", res_o0[:3], "gates:", [(fmt_mask(a, qnames5), fmt_mask(b, qnames5)) for a, b in res_o0[3]])
print("O001 raw:", res_o1[:3], "gates:", [(fmt_mask(a, qnames5), fmt_mask(b, qnames5)) for a, b in res_o1[3]])

# Wait! Check O000 ^ O001 on shared (v0..3, w20) care points!
# Evaluate res_o0 on O001 care points!
def eval_res(res, n, z):
    _, _, _, gates, bsol, dd, pairs = res
    ws = [(z >> i) & 1 for i in range(n)]
    for ma, mb in gates:
        va = ma & 1
        for j in range(len(ws)):
            if (ma >> (j + 1)) & 1: va ^= ws[j]
        vb = mb & 1
        for j in range(len(ws)):
            if (mb >> (j + 1)) & 1: vb ^= ws[j]
        ws.append(va & vb)
    out = bsol & 1
    for i in range(dd):
        if (bsol >> (1 + i)) & 1: out ^= ws[i]
    for idx, (i, j) in enumerate(pairs):
        if (bsol >> (1 + dd + idx)) & 1: out ^= ws[i] & ws[j]
    return out

dy01 = np.array([int(o_data[1][1][i]) ^ eval_res(res_o0, 5, int(o_data[1][0][i])) for i in range(len(o_data[1][0]))], dtype=np.int64)
res_d01 = find_best_hidden_quad("O001^O000", o_data[1][0], dy01, 5, max_hidden=1, trials=2000)
print("O001 ^ O000_poly:", res_d01[:3] if res_d01 else None)

# Check if O000 and O001 share a single hidden AND on (v0..3, w20)!
# i.e. Q00 (v0..4, w20) with 1 hidden AND h(v0..4, w20) + 1 more -> check!
# Actually check ALL 1-hidden ANDs on (v0..3, w20) that make BOTH O000 and O001 quadratic simultaneously!
o0, x0, yt0 = bitvecs(o_data[0][0], o_data[0][1], 5)
o1, x1, yt1 = bitvecs(o_data[1][0], o_data[1][1], 5)
shared_hits = []
for ma in range(2, 64):
    va0 = eval_aff(o0, x0, ma); va1 = eval_aff(o1, x1, ma)
    for mb in range(ma + 1, 64):
        if (ma & ~1) == (mb & ~1): continue
        g0 = va0 & eval_aff(o0, x0, mb)
        ok0, s0, _ = gf2_quad_check(o0, x0 + [g0], yt0)
        if not ok0: continue
        g1 = va1 & eval_aff(o1, x1, mb)
        ok1, s1, _ = gf2_quad_check(o1, x1 + [g1], yt1)
        if ok1:
            r0 = minimize_symp_rank(s0, 8)[0]
            r1 = minimize_symp_rank(s1, 8)[0]
            shared_hits.append((r0 + r1, r0, r1, ma, mb))
            if r0 + r1 <= 2:
                break
    if shared_hits and min(shared_hits)[0] <= 2:
        break
shared_hits.sort()
print(f"Shared 1-hidden AND making BOTH O000 and O001 quadratic: {len(shared_hits)} hits, best={shared_hits[:3]}")
