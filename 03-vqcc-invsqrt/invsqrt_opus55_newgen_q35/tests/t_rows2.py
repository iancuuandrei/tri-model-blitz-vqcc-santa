import sys, random
sys.path.insert(0, 'gen')
import numpy as np
from kit import Circ, Sim
import rows as R
rng = random.Random(2)
def test(nT, opspec, cin, nscr, nrow=4096):
    c = Circ(nq=22 + 12, nx=22)
    T = list(range(nT)); A = []; wi = nT
    for kind in opspec:
        if kind == 'w': A.append((wi, 0)); wi += 1
        elif kind == '1': A.append(1)
        else: A.append(None)
    cinl = cin
    if cin == 'w': cinl = (wi, 0); wi += 1
    d = R.row_add_debt(c, T, A, cinl)
    mid = len(c.ops)
    keep = c.free[:]
    c.free = c.free[:nscr]
    R.row_undo(c, T, A, cinl, debts=d)
    rows = np.array([rng.randrange(1, 1 << 22) for _ in range(nrow)], dtype=np.int64)
    s = Sim(c, rows=rows, outcome=5)
    s.run(mid); t1 = s.mean_toffoli()
    # check forward value
    tv = rows & ((1 << nT) - 1)
    av = np.zeros(nrow, np.int64)
    for i, l in enumerate(A):
        if l == 1: av += 1 << i
        elif isinstance(l, tuple): av += ((rows >> l[0]) & 1) << i
    cv = 0 if cin is None else (1 if cin == 1 else (rows >> cinl[0]) & 1)
    fok = np.array_equal(s.reg(T), (tv + av + cv) & ((1 << nT) - 1))
    s.run()
    ok = np.array_equal(s.reg(T), tv) and s.bs.x_restored() and not s.sign_any() and not s.zero_except(range(22))
    print(nT, ''.join(str(o) if o else '0' for o in opspec), cin, 'scr', nscr, 'fwd', fok, 'undo', ok, 'tof', t1, s.mean_toffoli() - t1)
for nscr in (2, 3, 4, 6):
    test(9, ['1','w','w','w','w','w','w','1', None], None, nscr)
for nscr in (2, 3):
    test(8, ['w','w','w','w','w','w','1', None], 1, nscr)
    test(7, ['w','w','w','w','w','1', None], 'w', nscr)
    test(4, ['w','w','1', None], 'w', nscr)
    test(2, ['1', None], 'w', nscr)
