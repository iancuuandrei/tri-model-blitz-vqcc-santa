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
F = 23
def amb(key, s, K):
    tab = np.zeros((K, 2), np.int64); np.add.at(tab, (key, s.astype(np.int64)), 1)
    return int(((tab[:, 0] > 0) & (tab[:, 1] > 0)).sum())
N = (1 << 27) + Nr
R = N.copy(); sig = {}; topb = {}; topa = {}
for t in range(19, 12, -1):
    s = R < 0; sig[t] = s
    topb[t] = ((R & ((1 << F) - 1)) >> (F - 1)) & 1
    R = np.where(s, R + (d << t), R - (d << t))
    topa[t] = ((R & ((1 << F) - 1)) >> (F - 1)) & 1
for t in (17, 16, 15, 14):
    prev = sig[t + 1].astype(np.int64)
    print(f't={t}: pre (d,top): {amb(dv*2+topb[t], sig[t], 128)}  pre (d,top,s+1): {amb(dv*4+topb[t]*2+prev, sig[t], 256)}  '
          f'post (d,top_after): {amb(dv*2+topa[t], sig[t], 128)}  post (d,top_after,s+1): {amb(dv*4+topa[t]*2+prev, sig[t], 256)}')
print('s19, s18 const:', sig[19].any(), sig[18].any())
