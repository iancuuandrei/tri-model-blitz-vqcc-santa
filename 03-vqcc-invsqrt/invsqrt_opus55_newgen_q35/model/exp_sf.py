import numpy as np, itertools
from chain import norm, root, MAX_X
from divmodel import nr_rows, signs_to_value
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = norm(x); q, d, delta = root(n)
S1 = nr_rows(delta << 5, d, 7, -12, -5); _, q1f = signs_to_value(S1)
S2, R2 = nr_rows(q1f, d, -1, -20, -13, return_R=True)
sf = S2[-1].astype(np.int64); dig = [s.astype(np.int64) for s in S2[:-1]]
print('R2 range', R2.min(), R2.max())
cands = {'1': np.ones(MAX_X, np.int64)}
for i in range(1, 7): cands[f'd{i}'] = (d >> i) & 1
for j in range(len(dig) - 6, len(dig)): cands[f's{j}'] = dig[j]
names = list(cands)
found = False
for r in range(1, 5):
    for combo in itertools.combinations(names, r):
        v = np.zeros(MAX_X, np.int64)
        for c_ in combo: v ^= cands[c_]
        if np.array_equal(v, sf):
            print('s_f =', ' ^ '.join(combo)); found = True; break
    if found: break
if not found: print('no small linear form')
