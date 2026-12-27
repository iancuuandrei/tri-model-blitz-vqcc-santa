# Folded MAIN rows: is sign(R before row t) a function of (d, top bit(s) of R mod 2^F)?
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
for off in (0, -1, -8000):
    Nreg = Nr + off   # offset absorbed in the constant
    N = (1 << 27) + Nr
    print('offset', off, 'Nreg range', Nreg.min(), Nreg.max())
    for F in (24, 23):
        R = N.copy()
        line = []
        for t in range(19, 12, -1):
            s = R < 0
            Rm = R & ((1 << F) - 1)
            top = (Rm >> (F - 1)) & 1
            top2 = (Rm >> (F - 2)) & 3
            # ambiguity of s given (d, top) and (d, top2)
            for name, key in (('d', dv), ('d+top', dv * 2 + top), ('d+top2', dv * 4 + top2)):
                tab = np.zeros((256, 2), np.int64)
                np.add.at(tab, (key, s.astype(np.int64)), 1)
                amb = int(((tab[:, 0] > 0) & (tab[:, 1] > 0)).sum())
                line.append(f'{name}:{amb}')
            fits = bool((np.abs(R) < (1 << (F - 1))).all())
            print(f'  F={F} row t={t}: fits={fits} ', ' '.join(line[-3:]))
            R = np.where(s, R + (d << t), R - (d << t))
