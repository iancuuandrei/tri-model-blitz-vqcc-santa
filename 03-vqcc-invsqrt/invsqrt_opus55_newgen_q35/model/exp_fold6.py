import numpy as np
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
def amb(key, s, K):
    tab = np.zeros((K, 2), np.int64); np.add.at(tab, (key, s.astype(np.int64)), 1)
    return int(((tab[:, 0] > 0) & (tab[:, 1] > 0)).sum())
for F in (23, 24):
    N = (1 << 27) + Nr
    R = N.copy()
    for t in range(19, 13, -1):
        s = (R < 0).astype(np.int64)
        Rm = R & ((1 << F) - 1)
        b = [(Rm >> (F - 1 - i)) & 1 for i in range(3)]
        R2 = np.where(s == 1, R + (d << t), R - (d << t))
        Rm2 = R2 & ((1 << F) - 1)
        a = [(Rm2 >> (F - 1 - i)) & 1 for i in range(3)]
        print(f'F={F} t={t}: pre top1 {amb(dv*2+b[0], s, 128)} top2 {amb(dv*4+b[0]*2+b[1], s, 256)} top3 {amb(dv*8+b[0]*4+b[1]*2+b[2], s, 512)}'
              f' | post top1 {amb(dv*2+a[0], s, 128)} top2 {amb(dv*4+a[0]*2+a[1], s, 256)} top3 {amb(dv*8+a[0]*4+a[1]*2+a[2], s, 512)}')
        R = R2
