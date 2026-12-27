# SPDX-License-Identifier: Apache-2.0
# Fast beam search of LINEAR tail-carry rules c_j = cst ^ c1 d_{j-1} ^ c2 d_{j-2} ^ cs s_j for DIV1 (F1) / DIV2 (F2),
# final remainder constrained to [-2, 1] (free leftover erase). Subsample for the beam, full validation at the end.
import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C
which, F = sys.argv[1], int(sys.argv[2])
NS = int(sys.argv[3]) if len(sys.argv) > 3 else 250000
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
key = d.astype(np.int64) * 65536 + (delta + 32768)
uk = np.unique(key)
duA = (uk // 65536).astype(np.int64); deA = (uk % 65536 - 32768).astype(np.int64)
rng = np.random.default_rng(11)
sub = rng.choice(len(uk), min(NS, len(uk)), replace=False)


def setup(du, de):
    if which == 'div1':
        exps = [t + F for t in range(5, -13, -1)]; R0in = de << F
        ref = de.astype(np.float64) / du * 2 ** 13
        scale = 1.0
    else:
        S1 = C.div1(de, du, F1=20); V = C.div2_dividend(S1)
        exps = [t - 8 + F for t in range(17, -1, -1)]; R0in = V << F
        ref = V.astype(np.float64) * 2 ** 8 / du * 2
        scale = 0.5
    nex = sum(1 for e in exps if e >= 0)
    S0, R0 = C.nr_div(R0in, du, exps[:nex], return_R=True)
    Vex = C.odd_value(S0[:-1])
    return dict(du=du, R0=R0, Vex=Vex, ref=ref, scale=scale, ntail=len(exps) - nex)


def run(st, rules):
    du = st['du']; R = st['R0'].copy(); nt = st['ntail']
    acc = st['Vex'].copy()
    for j in range(1, nt + 1):
        s = (R < 0).astype(np.int64)
        acc = 2 * acc + (1 - 2 * s)
        if j - 1 < len(rules):
            cst, c1, c2, cs = rules[j - 1]
            c = cst ^ (c1 * ((du >> (j - 1)) & 1)) ^ (c2 * (((du >> (j - 2)) & 1) if j >= 2 else 0)) ^ (cs * s)
        else:
            c = (du >> (j - 1)) & 1
        D = (du >> j) + c
        R = np.where(s == 1, R + D, R - D)
    sf = (R < 0).astype(np.int64)
    mid2 = 2 * acc + (1 - 2 * sf)
    e = (mid2.astype(np.float64) - st['ref']) * st['scale']
    return e, (int(R.min()), int(R.max()))


t0 = time.time()
stS = setup(duA[sub], deA[sub])
nt = stS['ntail']
LIN = [(cst, c1, c2, cs) for cst in (0, 1) for c1 in (0, 1) for c2 in (0, 1) for cs in (0, 1)]
beam = [()]
for j in range(1, nt + 1):
    cand = []
    for pref in beam:
        for r in LIN:
            rules = pref + (r,)
            e, rr = run(stS, rules)
            half = (e.max() - e.min()) / 2
            bad = 0 if j < nt or (rr[0] >= -2 and rr[1] <= 1) else 100
            cand.append((half + bad, rules, (e.min(), e.max()), rr))
    cand.sort(key=lambda t: t[0])
    beam = [c[1] for c in cand[:10]]
    b = cand[0]
    print(f'{which} F={F} tail {j}/{nt} {time.time()-t0:.0f}s half {b[0]:.3f} err [{b[2][0]:.2f},{b[2][1]:.2f}] R {b[3]} rules {b[1]}', flush=True)
stA = setup(duA, deA)
for r in beam[:5]:
    e, rr = run(stA, r)
    print(f'FULL {which} F={F} half {(e.max()-e.min())/2:.3f} err [{e.min():.3f},{e.max():.3f}] R {rr} rules {r}', flush=True)
