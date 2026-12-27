import sys, random
sys.path.insert(0, 'gen')
import numpy as np
from kit import Circ, Sim
import rows as R
rng = random.Random(4)
nT = 9; A = [1] + [(9 + i, 0) for i in range(6)] + [1, None]; T = list(range(9))
for nscr in (6, 4):
    c = Circ(nq=34, nx=22)
    d = R.row_add_debt(c, T, A, None)
    print('debts', d)
    c.free = c.free[:nscr]
    R.row_undo(c, T, A, None, debts=d)
    rows = np.array([rng.randrange(1, 1 << 22) for _ in range(2048)], dtype=np.int64)
    s = Sim(c, rows=rows, outcome=5).run()
    print(nscr, 'values ok', s.bs.x_restored(), 'scratch', s.zero_except(range(22)), 'sign', s.sign_any())
