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
N = (1 << 27) + Nr
S = nr_rows(N << 6, d, 25, 0, 0)
dv = (d - 129) // 2
# d as a function of top digits s17..s_j (s19,s18 const)
key = np.zeros(MAX_X, np.int64)
for i, t in enumerate(range(19, -7, -1)):
    key = key * 2 + S[i].astype(np.int64)
    if t > 17: continue
    # count keys mapping to >1 d value
    u, inv = np.unique(key, return_inverse=True)
    dmin = np.full(len(u), 999); dmax = np.full(len(u), -1)
    np.minimum.at(dmin, inv, dv); np.maximum.at(dmax, inv, dv)
    amb = (dmin != dmax).sum()
    print(f'top digits s17..s{t}: keys {len(u)}, ambiguous keys {amb}, inputs ambiguous {(dmin[inv] != dmax[inv]).sum()}')
    if amb == 0: break
