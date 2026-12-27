import numpy as np, pickle
from chain import norm, root, MAX_X
from divmodel import nr_rows, signs_to_value
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = norm(x); q, d, delta = root(n)
S1 = nr_rows(delta << 5, d, 7, -12, -5); _, q1f = signs_to_value(S1)
S2 = nr_rows(q1f, d, -1, -20, -13); _, q2f = signs_to_value(S2)
Pf = -q2f.astype(np.float64) / 2.0
C = 0.375 * Pf**2 / 2**25 + 0.3125 * Pf**3 / 2**51 + (35/128) * Pf**4 / 2**77
Nr = np.minimum(np.round(Pf + C).astype(np.int64), (1 << 20) - 1)
dv = (d - 129) // 2
F = 23
N = (1 << 27) + Nr
R = N.copy(); sig = {}; topb = {}; topa = {}
for t in range(19, 12, -1):
    s = R < 0; sig[t] = s.astype(np.int64)
    topb[t] = ((R & ((1 << F) - 1)) >> (F - 1)) & 1
    R = np.where(s, R + (d << t), R - (d << t))
    topa[t] = ((R & ((1 << F) - 1)) >> (F - 1)) & 1

def table(inputs, out, name):
    # inputs: list of (array, nbits); key = combined index; table entries: -1 dc, 0, 1
    key = np.zeros(MAX_X, np.int64); nb = 0
    for arr, b in inputs:
        key |= arr << nb; nb += b
    T = -np.ones(1 << nb, np.int64)
    for v in (0, 1):
        sel = np.unique(key[out == v]); T[sel] = np.where(T[sel] == 1 - v, 9, v)
    assert not (T == 9).any(), name
    print(name, 'inputs', nb, 'care', (T >= 0).sum(), 'ones', (T == 1).sum())
    return T
funcs = {}
funcs['s17_pre'] = table([(dv, 6), (topb[17], 1)], sig[17], 's17_pre')
funcs['s17_post'] = table([(dv, 6), (topa[17], 1)], sig[17], 's17_post')
funcs['s16_pre'] = table([(dv, 6), (topb[16], 1)], sig[16], 's16_pre')
funcs['s15_pre'] = table([(dv, 6), (topb[15], 1), (sig[16], 1)], sig[15], 's15_pre')
funcs['s16_from_s15'] = table([(dv, 6), (sig[15], 1)], sig[16], 's16_from_s15')
funcs['s14_pre'] = table([(dv, 6), (topb[14], 1), (sig[15], 1)], sig[14], 's14_pre')
funcs['s14_post'] = table([(dv, 6), (topa[14], 1)], sig[14], 's14_post')
funcs['s15_from_s13'] = table([(dv, 6), (sig[13], 1)], sig[15], 's15_from_s13')
funcs['s16_from_s13'] = table([(dv, 6), (sig[13], 1)], sig[16], 's16_from_s13')
funcs['s17_from_s13'] = table([(dv, 6), (sig[13], 1)], sig[17], 's17_from_s13')
funcs['s14_from_s13'] = table([(dv, 6), (sig[13], 1)], sig[14], 's14_from_s13')
pickle.dump(funcs, open('../analysis/fold_tables.pkl', 'wb'))
# show s17_pre as a function of d for top=0/1
for nm in ('s17_pre', 's16_pre', 's14_post'):
    T = funcs[nm]
    print(nm, 'top0:', ''.join('.' if T[v] < 0 else str(T[v]) for v in range(64)))
    print(nm, 'top1:', ''.join('.' if T[v + 64] < 0 else str(T[v + 64]) for v in range(64)))
