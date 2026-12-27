import numpy as np
from chain import norm, root, MAX_X
from divmodel import nr_rows, signs_to_value
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = norm(x); q, d, delta = root(n)
S1 = nr_rows(delta << 5, d, 7, -12, -5); _, q1f = signs_to_value(S1)
S2 = nr_rows(q1f, d, -1, -20, -13)
sf = S2[-1].astype(np.uint8)
cols = [np.ones(MAX_X, np.uint8)] + [((d >> i) & 1).astype(np.uint8) for i in range(1, 7)] + [s.astype(np.uint8) for s in S2[:-1]]
names = ['1'] + [f'd{i}' for i in range(1, 7)] + [f's{-1 - j}' for j in range(20)]
# exact GF(2) least squares via unique rows
X = np.stack(cols, 1)
key = np.packbits(np.concatenate([X, sf[:, None]], 1), axis=1)
u, idx = np.unique(key, axis=0, return_index=True)
M = np.concatenate([X[idx], sf[idx, None]], 1).copy()
print('unique rows', len(M))
r = 0; piv = []
for col in range(M.shape[1] - 1):
    sel = np.nonzero(M[r:, col])[0]
    if not len(sel): continue
    p = r + sel[0]; M[[r, p]] = M[[p, r]]
    hit = np.nonzero(M[:, col])[0]; hit = hit[hit != r]; M[hit] ^= M[r]
    piv.append(col); r += 1
incons = np.any((M[:, :-1].sum(1) == 0) & (M[:, -1] == 1))
print('consistent:', not incons)
if not incons:
    coef = {}
    for i, col in enumerate(piv):
        coef[names[col]] = int(M[i, -1])
    terms = [nm for nm, c_ in coef.items() if c_]
    print('s_f =', ' ^ '.join(terms))
    v = np.zeros(MAX_X, np.uint8)
    for t in terms: v ^= cols[names.index(t)]
    print('verified on all x:', np.array_equal(v, sf))
