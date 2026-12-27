import sys, random
sys.path.insert(0, 'gen')
import numpy as np
from kit import Circ, Sim
import rows as R
rng = random.Random(3)
def test(nT, opspec, cin, nscr, nrow=2048):
    c = Circ(nq=22 + 12, nx=22)
    T = list(range(nT)); A = []; wi = nT
    for kind in opspec:
        if kind == 'w': A.append((wi, 0)); wi += 1
        elif kind == '1': A.append(1)
        else: A.append(None)
    cinl = cin
    if cin == 'w': cinl = (wi, 0); wi += 1
    c.free = c.free[:nscr]
    R.row_add_clean(c, T, A, cinl)
    rows = np.array([rng.randrange(1, 1 << 22) for _ in range(nrow)], dtype=np.int64)
    s = Sim(c, rows=rows, outcome=5).run()
    tv = rows & ((1 << nT) - 1)
    av = np.zeros(nrow, np.int64)
    for i, l in enumerate(A):
        if l == 1: av += 1 << i
        elif isinstance(l, tuple): av += ((rows >> l[0]) & 1) << i
    cv = 0 if cin is None else (1 if cin == 1 else (rows >> cinl[0]) & 1)
    exp = (tv + av + cv) & ((1 << nT) - 1)
    got = s.reg(T)
    others = [w for w in range(nT, 22)]
    ok_others = all(np.array_equal(s.wire(w), (rows >> w) & 1) for w in others)
    print(nT, cin, 'scr', nscr, 'sum ok', np.array_equal(got, exp), 'operands restored', ok_others, 'sign', s.sign_any(), 'scratch', s.zero_except(range(22)))
test(9, ['1','w','w','w','w','w','w','1', None], None, 4)
test(9, ['1','w','w','w','w','w','w','1', None], None, 2)
test(7, ['w','w','w','w','w','1', None], 'w', 2)
