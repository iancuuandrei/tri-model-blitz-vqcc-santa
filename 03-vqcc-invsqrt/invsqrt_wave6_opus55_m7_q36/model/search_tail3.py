# SPDX-License-Identifier: Apache-2.0
# Beam search of LINEAR tail-carry rules (c_j = cst ^ c1 d_{j-1} ^ c2 d_{j-2} ^ cs s_j) for DIV1 (F1) and DIV2 (F2),
# with the final remainder constrained to [-2, 1] (free leftover erase: LSB linear, bit 1 = final sign).
# Usage: search_tail3.py div1 F1 | div2 F2 [F1 for the exact DIV1 feeding it is 20]
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C
which, F = sys.argv[1], int(sys.argv[2])
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
key = d.astype(np.int64) * 65536 + (delta + 32768)
uk = np.unique(key)
du = (uk // 65536).astype(np.int64); deu = (uk % 65536 - 32768).astype(np.int64)
def bit(i): return np.zeros_like(du) if i < 0 else (du >> i) & 1
if which == 'div1':
    exps = [t + F for t in range(5, -13, -1)]; R0in = deu << F
    ref = deu.astype(np.float64) / du * 2 ** 13          # D1 exact in units of mid_value2
else:
    S1 = C.div1(deu, du, F1=20); V = C.div2_dividend(S1)
    exps = [t - 8 + F for t in range(17, -1, -1)]; R0in = V << F
    ref = V.astype(np.float64) * 2 ** 8 / du * 2
nex = sum(1 for e in exps if e >= 0); ntail = len(exps) - nex
S0, R0 = C.nr_div(R0in, du, exps[:nex], return_R=True); S0 = S0[:-1]
LIN = [(cst, c1, c2, cs) for cst in (0, 1) for c1 in (0, 1) for c2 in (0, 1) for cs in (0, 1)]
def run(rules):
    R = R0.copy(); S = list(S0)
    for j in range(1, ntail + 1):
        s = (R < 0).astype(np.int64)
        S.append(s.astype(bool))
        if j - 1 < len(rules):
            cst, c1, c2, cs = rules[j - 1]
            c = cst ^ (c1 * bit(j - 1)) ^ (c2 * bit(j - 2)) ^ (cs * s)
        else:
            c = bit(j - 1)
        D = (du >> j) + c
        R = np.where(s == 1, R + D, R - D)
    S.append(R < 0)
    e = C.mid_value2(S).astype(np.float64) - ref
    if which == 'div2':
        e = e / 2.0                                       # P units
    return e, (int(R.min()), int(R.max()))
t0 = time.time()
beam = [()]
for j in range(1, ntail + 1):
    cand = []
    for pref in beam:
        for r in LIN:
            rules = pref + (r,)
            e, rr = run(rules)
            half = (e.max() - e.min()) / 2
            bad = 0 if j < ntail or (rr[0] >= -2 and rr[1] <= 1) else 100
            cand.append((half + bad, rules, (e.min(), e.max()), rr))
    cand.sort(key=lambda t: t[0])
    beam = [c[1] for c in cand[:6]]
    b = cand[0]
    print(f'{which} F={F} tail {j}/{ntail} {time.time()-t0:.0f}s half {b[0]:.3f} err [{b[2][0]:.2f},{b[2][1]:.2f}] R {b[3]} rules {b[1]}', flush=True)
print('BEST', which, F, beam[0])
