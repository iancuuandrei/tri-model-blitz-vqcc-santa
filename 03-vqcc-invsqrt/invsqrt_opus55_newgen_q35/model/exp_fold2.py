import numpy as np
from chain import norm, root, MAX_X
from divmodel import nr_rows, signs_to_value
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = norm(x); q, d, delta = root(n)
S1 = nr_rows(delta << 5, d, 7, -12, -5); _, q1f = signs_to_value(S1)
S2 = nr_rows(q1f, d, -1, -20, -13); _, q2f = signs_to_value(S2)
Pf = -q2f.astype(np.float64) / 2.0
C = 0.375 * Pf**2 / 2**25 + 0.3125 * Pf**3 / 2**51 + (35/128) * Pf**4 / 2**77
Nr = np.round(Pf + C).astype(np.int64)
dv = (d - 129) // 2
for F, rows in ((24, (15,)), (23, (15, 14))):
    N = (1 << 27) + Nr
    R = N.copy()
    for t in range(19, 12, -1):
        s = R < 0
        if t in rows:
            Rm = R & ((1 << F) - 1); top = (Rm >> (F - 1)) & 1
            key = dv * 2 + top
            tab = np.zeros((128, 2), np.int64)
            np.add.at(tab, (key, s.astype(np.int64)), 1)
            for kk in np.nonzero((tab[:, 0] > 0) & (tab[:, 1] > 0))[0]:
                sel = key == kk
                print(f'F={F} t={t} d={129 + 2 * (kk // 2)} top={kk % 2} counts s0={tab[kk,0]} s1={tab[kk,1]}; minority x:',
                      x[sel & (s == (tab[kk, 0] > tab[kk, 1]))][:10], 'R range', R[sel].min(), R[sel].max())
        R = np.where(s, R + (d << t), R - (d << t))
