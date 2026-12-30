# SPDX-License-Identifier: Apache-2.0
"""Extract and verify exact 18.0-T reversible gate formulas for w21(v0..6, w20) on 3 clean ancillas."""
import sys, json
import numpy as np
sys.path.insert(0, str(__file__.rsplit("exp", 1)[0]))
from exp.find_w21_circuit import get_w21_data, bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic, verify_factored

pts, y = get_w21_data()
tab = {(int(z) & 127, (int(z) >> 7) & 1): int(yi) for z, yi in zip(pts, y)}

def q10_val(vi, a):
    v1, v2, v3, v4 = (vi>>1)&1, (vi>>2)&1, (vi>>3)&1, (vi>>4)&1
    return v2 ^ v3 ^ v4 ^ (v1 & v3) ^ (v1 & a) ^ (v3 & a)

def extract_leaf(name, spts, sy, n, h_gate=None):
    ones, xs, yt = bitvecs(np.array(spts), np.array(sy), n)
    gates = []
    ws = list(xs)
    if h_gate is not None:
        ma, mb = h_gate
        ws.append(eval_aff(ones, ws, ma) & eval_aff(ones, ws, mb))
        gates.append((ma, mb))
    res = quad_solve_min_rank(ones, ws, yt, max_enum=12)
    assert res is not None, f"{name} failed!"
    rk, bsol, dd, pairs = res
    const, lin, prods = factor_quadratic(bsol, dd, pairs)
    assert len(prods) == rk
    assert verify_factored(ones, xs, yt, gates, const, lin, prods), f"{name} verify failed!"
    print(f"{name:12s}: n={n}, h={gates}, rk={rk}, const={const}, lin={lin:#x}, prods={prods}")
    return dict(n=n, gates=gates, const=const, lin=lin, prods=prods)

# 1. Q10 (n=6: v0..4, w20): rank 1, 0 hidden
spts, sy = [], []
for (vi, a), val in sorted(tab.items()):
    if (vi >> 5) == 2: spts.append((vi & 31) | (a << 5)); sy.append(val)
L_Q10 = extract_leaf("Q10", spts, sy, 6, None)

# 2. Q01^Q10 (n=6: v0..4, w20): h = v3 & v4 -> ma=1<<4=16, mb=1<<5=32, rank 1
spts, sy = [], []
for (vi, a), val in sorted(tab.items()):
    if (vi >> 5) == 1: spts.append((vi & 31) | (a << 5)); sy.append(val ^ q10_val(vi, a))
L_Q01d = extract_leaf("Q01^Q10", spts, sy, 6, (16, 32))

# 3. Q11 (n=6: v0..4, w20): h = (v1^v2) & (v1^v4) -> ma=(1<<2)|(1<<3)=12, mb=(1<<2)|(1<<5)=36, rank 1
spts, sy = [], []
for (vi, a), val in sorted(tab.items()):
    if (vi >> 5) == 3: spts.append((vi & 31) | (a << 5)); sy.append(val)
L_Q11 = extract_leaf("Q11", spts, sy, 6, (12, 36))

# 4. O000 (n=5: v0..3, w20): h = v2 & v3 -> ma=1<<3=8, mb=1<<4=16, rank 1
spts, sy = [], []
for (vi, a), val in sorted(tab.items()):
    if (vi >> 4) == 0: spts.append((vi & 15) | (a << 4)); sy.append(val)
L_O000 = extract_leaf("O000", spts, sy, 5, (8, 16))

# 5. O001 (n=5: v0..3, w20): h = (v0^v1) & (v0^v3) -> ma=(1<<1)|(1<<2)=6, mb=(1<<1)|(1<<4)=18, rank 1
spts, sy = [], []
for (vi, a), val in sorted(tab.items()):
    if (vi >> 4) == 1: spts.append((vi & 15) | (a << 4)); sy.append(val)
L_O001 = extract_leaf("O001", spts, sy, 5, (6, 18))

# Verify complete 5-leaf expression on ALL 191 care points!
def eval_leaf(L, bits):
    ws = list(bits)
    for ma, mb in L["gates"]:
        va = ma & 1
        for j in range(len(ws)):
            if (ma >> (j + 1)) & 1: va ^= ws[j]
        vb = mb & 1
        for j in range(len(ws)):
            if (mb >> (j + 1)) & 1: vb ^= ws[j]
        ws.append(va & vb)
    val = L["const"]
    for j in range(len(ws)):
        if (L["lin"] >> j) & 1: val ^= ws[j]
    for ma, mb in L["prods"]:
        va = ma & 1
        for j in range(len(ws)):
            if (ma >> (j + 1)) & 1: va ^= ws[j]
        vb = mb & 1
        for j in range(len(ws)):
            if (mb >> (j + 1)) & 1: vb ^= ws[j]
        val ^= (va & vb)
    return val

for (vi, a), expected in tab.items():
    b6 = [(vi >> i) & 1 for i in range(5)] + [a]
    b5 = [(vi >> i) & 1 for i in range(4)] + [a]
    v4, v5, v6 = (vi >> 4) & 1, (vi >> 5) & 1, (vi >> 6) & 1
    s00 = (1 ^ v6) & (1 ^ v5)
    s01 = (1 ^ v6) & v5
    s11 = v6 & v5
    got = ((v6 ^ v5) & eval_leaf(L_Q10, b6)) ^ (s01 & eval_leaf(L_Q01d, b6)) ^ (s11 & eval_leaf(L_Q11, b6)) \
          ^ ((s00 & (1 ^ v4)) & eval_leaf(L_O000, b5)) ^ ((s00 & v4) & eval_leaf(L_O001, b5))
    assert got == expected, (vi, a, got, expected)
print("ALL 191 CARE POINTS VERIFIED 100% EXACT!")
open("architecture/neon58_main/exp/w21_leaves.json", "w").write(json.dumps(
    dict(Q10=L_Q10, Q01d=L_Q01d, Q11=L_Q11, O000=L_O000, O001=L_O001), indent=2))
