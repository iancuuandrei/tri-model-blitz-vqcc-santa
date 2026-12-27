import numpy as np, itertools
from chain import norm, root, MAX_X
from divmodel import nr_rows, signs_to_value
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = norm(x); q, d, delta = root(n)
S1, R1 = nr_rows(delta << 5, d, 7, -12, -5, return_R=True)
_, q1f = signs_to_value(S1)
print('DIV1 R_f bit0 values', np.unique(R1 & 1), ' (expect const 1)')
for lo2, p2 in ((-19, -13), (-20, -13)):
    S2, R2 = nr_rows(q1f, d, -1, lo2, p2, return_R=True)
    b0 = R2 & 1; b1 = (R2 >> 1) & 1
    d6 = (d >> 6) & 1
    print(f'DIV2 lo={lo2}: bit0 == ~d6: {np.all(b0 == 1 - d6)}, bit0 uniq {np.unique(b0)}; bit1 mean {b1.mean():.3f}')
    # bit1 as GF(2) function: try linear fit over (1, d bits, digit bits)
    dbits = [((d >> i) & 1) for i in range(1, 7)]
    digs = [s.astype(np.int64) for s in S2]
    feats = [np.ones(MAX_X, np.int64)] + dbits + digs
    # quadratic terms digit*dbit
    names = ['1'] + [f'd{i}' for i in range(1, 7)] + [f's{j}' for j in range(len(digs))]
    def gf2_solve(cols, y, sample=200000):
        idx = np.random.default_rng(0).choice(MAX_X, sample, replace=False)
        M = np.stack([c[idx] for c in cols] + [y[idx]], 1).astype(np.uint8) % 2
        r = 0; piv = []
        for col in range(M.shape[1] - 1):
            sel = np.nonzero(M[r:, col])[0]
            if not len(sel): continue
            p = r + sel[0]; M[[r, p]] = M[[p, r]]
            hit = np.nonzero(M[:, col])[0]; hit = hit[hit != r]; M[hit] ^= M[r]
            piv.append(col); r += 1
            if r == M.shape[0]: break
        inconsistent = np.any((M[:, :-1].sum(1) == 0) & (M[:, -1] == 1))
        return not inconsistent
    print('   bit1 linear in (1,d,digits)?', gf2_solve(feats, b1))
    quad = feats + [a * b for a, b in itertools.product(dbits, digs)] + [a * b for a, b in itertools.combinations(digs, 2)]
    print('   bit1 quadratic (d*digit, digit*digit)?', gf2_solve(quad, b1))
