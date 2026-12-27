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
def amb(key, s, K):
    tab = np.zeros((K, 2), np.int64); np.add.at(tab, (key, s.astype(np.int64)), 1)
    return int(((tab[:, 0] > 0) & (tab[:, 1] > 0)).sum())
for F in (24, 23):
    N = (1 << 27) + Nr
    R = N.copy(); hist = {}
    for t in range(19, 12, -1):
        s = R < 0
        Rm = R & ((1 << F) - 1); top = (Rm >> (F - 1)) & 1
        hist[t] = (s, top)
        if t <= 16:
            res = [f'd+top:{amb(dv*2+top, s, 128)}']
            if t + 1 in hist:
                res.append(f'd+top+s(t+1):{amb(dv*4+top*2+hist[t+1][0], s, 256)}')
                res.append(f'd+top+top(t+1):{amb(dv*4+top*2+hist[t+1][1], s, 256)}')
            if t + 2 in hist:
                res.append(f'd+top+s(t+1)+s(t+2):{amb(dv*8+top*4+hist[t+1][0]*2+hist[t+2][0], s, 512)}')
            print(f'F={F} t={t}', ' '.join(res))
        R = np.where(s, R + (d << t), R - (d << t))
