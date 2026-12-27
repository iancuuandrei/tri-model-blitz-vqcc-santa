# greedy search of quadratic-garbage tail rules for DIV1 (F1=4) and DIV2 (F2=0):
# c_j = a XOR (s_j AND b) XOR (sp AND b2), a,b,b2 linear in (r = d_{j-1}, r2 = d_{j-2}) plus constant; sp = previous row's sign
import sys, itertools, time
import numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import chain7 as C
which = sys.argv[1]
x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
key = d.astype(np.int64) * 65536 + (delta + 32768)
uk = np.unique(key)
rng = np.random.default_rng(7)
sub = rng.choice(uk, 150000, replace=False)
du = (sub // 65536).astype(np.int64); deu = (sub % 65536 - 32768).astype(np.int64)
def bit(i): return np.zeros_like(du) if i < 0 else (du >> i) & 1
LIN = [(0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1)]   # (const, r, r2) coefficients
def lin(c, j):
    cst, cr, cr2 = c
    return (cst ^ (cr * bit(j - 1)) ^ (cr2 * bit(j - 2))).astype(np.int64)
if which == 'div1':
    F = 4; exps_exact = [t + F for t in range(5, -5, -1)]; R0in = deu << F; ntail = 8
    S0, R0 = C.nr_div(R0in, du, exps_exact, return_R=True); S0 = S0[:-1]
    ref = deu.astype(np.float64) / du * 2 ** 13
    def value(S): return C.mid_value2(S).astype(np.float64)
else:
    # DIV2 on the exact (F1=20) DIV1 output so only DIV2's rule matters
    S1 = C.div1(deu, du, F1=20); V = C.div2_dividend(S1)
    exps_exact = [t - 8 for t in range(17, 7, -1)]; ntail = 8
    S0, R0 = C.nr_div(V, du, exps_exact, return_R=True); S0 = S0[:-1]
    ref = V.astype(np.float64) * 2 ** 8 / du * 2   # 2P exact for this V
    def value(S): return C.mid_value2(S).astype(np.float64)
def run(rules):
    R = R0.copy(); S = list(S0); sp = S0[-1].astype(np.int64)
    for j in range(1, ntail + 1):
        s = (R < 0).astype(np.int64)
        S.append(s.astype(bool))
        if j - 1 < len(rules):
            a, b, b2 = rules[j - 1]
            c = lin(a, j) ^ (s & lin(b, j)) ^ (sp & lin(b2, j))
        else:
            c = bit(j - 1)
        D = (du >> j) + c
        R = np.where(s == 1, R + D, R - D)
        sp = s
    S.append(R < 0)
    v = value(S)
    e = v - ref
    rng_ = (R.min(), R.max())
    return e, rng_
def score(rules):
    e, rr = run(rules)
    bias = (e.max() + e.min()) / 2
    return (e.max() - e.min()) / 2, rr, bias, np.sqrt(((e - bias) ** 2).mean())
t0 = time.time()
beam = [()]
for j in range(1, ntail + 1):
    cand = []
    for pref in beam:
        for a in LIN:
            for b in ((0,0,0),(1,0,0)):
                for b2 in ((0,0,0),):
                    rules = pref + ((a, b, b2),)
                    sc = score(rules)
                    # require final remainder within 2 bits ([-2, 1]) only at the last row
                    cand.append((sc[0] + (0 if (j < ntail or (sc[1][0] >= -2 and sc[1][1] <= 1)) else 100), rules, sc))
    cand.sort(key=lambda t: (t[0], t[2][3]))
    beam = [c[1] for c in cand[:5]]
    print(j, f'{time.time()-t0:.0f}s best halfrange {cand[0][0]:.3f} R {cand[0][2][1]} bias {cand[0][2][2]:.2f} rms {cand[0][2][3]:.3f} rule {cand[0][1][-1]}', flush=True)
print('BEST', which, beam[0])
