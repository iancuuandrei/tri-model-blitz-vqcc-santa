import sys, random
sys.path.insert(0, 'gen')
import numpy as np
from kit import Circ, Sim
import rows as R
rng = random.Random(1)
def test(nT, opspec, cin, mode, nrow=4096):
    # x register: T (nT bits) then operand wires
    c = Circ(nq=40, nx=22)
    T = list(range(nT))
    A = []; wi = nT
    for kind in opspec:
        if kind == 'w': A.append((wi, 0)); wi += 1
        elif kind == 'n': A.append((wi, 1)); wi += 1
        elif kind == '1': A.append(1)
        else: A.append(None)
    cinl = cin
    if cin == 'w': cinl = (wi, 0); wi += 1
    assert wi <= 22
    if mode == 'clean':
        R.add_clean(c, T, A, cinl)
    else:
        d = R.add_debt(c, T, A, cinl)
        mid = len(c.ops)
        R.add_undo(c, T, A, cinl, debts=d)
    rows = np.array([rng.randrange(1, 1 << 22) for _ in range(nrow)], dtype=np.int64)
    s = Sim(c, rows=rows, outcome=3)
    if mode == 'clean':
        s.run()
        tv = rows & ((1 << nT) - 1)
        av = np.zeros(nrow, np.int64)
        for i, l in enumerate(A):
            if l == 1: av += 1 << i
            elif isinstance(l, tuple): av += (((rows >> l[0]) & 1) ^ l[1]) << i
        cv = 0 if cin is None else (1 if cin == 1 else (rows >> cinl[0]) & 1)
        exp = (tv + av + cv) & ((1 << nT) - 1)
        ok = np.array_equal(s.reg(T), exp) and not s.sign_any() and not s.zero_except(range(22))
        print('clean', nT, opspec, cin, 'ok' if ok else 'FAIL', 'tof', s.mean_toffoli())
    else:
        s.run(mid)
        tv = rows & ((1 << nT) - 1)
        s.run()
        ok = np.array_equal(s.reg(T), tv) and s.bs.x_restored() and not s.sign_any() and not s.zero_except(range(22))
        print('debt+undo', nT, opspec, cin, 'ok' if ok else 'FAIL', 'tof', s.mean_toffoli())
for mode in ('clean', 'debt'):
    test(9, ['1','w','w','w','w','w','w','1', None], None, mode)
    test(8, ['w','w','w','w','w','w','1', None], 1, mode)
    test(6, ['w','w','w','1', None, None], 'w', mode)
    test(5, ['n','w','1', None, None], 'w', mode)
    test(4, ['1', 'w', None, None], None, mode)
