# MAIN leading digits for m=6: which signs are constant / functions of d / of (d, later sign).
import numpy as np, itertools
from chain import norm, root, MAX_X
from divmodel import nr_rows, signs_to_value
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = norm(x); q, d, delta = root(n)
S1 = nr_rows(delta << 5, d, 7, -12, -5); _, q1f = signs_to_value(S1)
S2 = nr_rows(q1f, d, -1, -20, -13); _, q2f = signs_to_value(S2)
Pf = -q2f.astype(np.float64) / 2.0
C = 0.375 * Pf**2 / 2**25 + 0.3125 * Pf**3 / 2**51 + (35/128) * Pf**4 / 2**77
Nr = np.round(Pf + C).astype(np.int64)
print('Nreg range', Nr.min(), Nr.max(), 'P range', Pf.min(), Pf.max(), 'C range', C.min(), C.max())
N = (1 << 27) + Nr
# exact MAIN rows t=19..-6 on N*2^6 (units 2^-6)
S = nr_rows(N << 6, d, 19 + 6, 0, 0)   # rows in units: t+6
names = [f's{t}' for t in range(19, -7, -1)] + ['sf']
dv = (d - 129) // 2   # 6-bit variable part
for i in range(8):
    s = S[i]
    print(names[i], 'mean', s.mean().round(4), end='  ')
    # function of d alone?
    tab = np.zeros((64, 2), np.int64)
    np.add.at(tab, (dv, s.astype(np.int64)), 1)
    amb = ((tab[:, 0] > 0) & (tab[:, 1] > 0)).sum()
    print('d-ambiguous patterns', amb, end='  ')
    for j in range(i + 1, min(i + 6, len(S))):
        tab = np.zeros((128, 2), np.int64)
        np.add.at(tab, (dv * 2 + S[j].astype(np.int64), s.astype(np.int64)), 1)
        amb = ((tab[:, 0] > 0) & (tab[:, 1] > 0)).sum()
        print(f'|(d,{names[j]}) amb {amb}', end=' ')
    print()
