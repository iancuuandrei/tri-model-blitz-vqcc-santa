import sys, time, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'gen')); sys.path.insert(0, os.path.join(HERE, '..', 'model'))
import numpy as np
from kit import Circ, Sim
import norm as NM, root7 as RT, stage_div as SD
import chain7 as M, tailrules as TR
rules1 = [tuple(r) for r in json.loads(sys.argv[1])] if len(sys.argv) > 1 else None
rules2 = [tuple(r) for r in json.loads(sys.argv[2])] if len(sys.argv) > 2 else None
NQ = int(sys.argv[3]) if len(sys.argv) > 3 else 36
t0 = time.time()
c = Circ(NQ)
X = list(range(22))
F = NM.norm_forward(c, X); RT.root_forward(c, X); RT.centre_forward(c, X)
cut0 = len(c.ops)
dv = SD.DivStage(c, X, F1=4, rules1=rules1, rules2=rules2)
print('free before DIV1', c.nfree())
dv.div1_forward(); cut1 = len(c.ops)
dv.div2_forward(); cut2 = len(c.ops)
print('free after DIV2', c.nfree())
dv.div2_undo(); cut3 = len(c.ops)
dv.div1_undo(); cut4 = len(c.ops)
RT.centre_undo(c, X); RT.root_undo(c, X); NM.norm_undo(c, X, F)
x = M.xs_all(); n, k = M.norm(x); Q, d, delta = M.root(n)
car1 = TR.make_lin(rules1) if rules1 else None
car2 = TR.make_lin(rules2) if rules2 else None
S1 = M.nr_div(delta << 4, d, [t + 4 for t in range(5, -13, -1)], car1)
V = M.div2_dividend(S1)
S2 = M.nr_div(V, d, [t - 8 for t in range(17, -1, -1)], car2)
s = Sim(c, outcome=13).run(cut0); ta = s.mean_toffoli()
s.run(cut1); tb = s.mean_toffoli()
ok1 = all(np.array_equal(s.wire(dv.Rg1[t + 10]), S1[i].astype(np.int64)) for i, t in enumerate(range(5, -13, -1)))
okf = np.array_equal(s.wire(dv.Rg1[-3]), S1[-1].astype(np.int64)); okl = bool(np.all(s.wire(dv.Rg1[-4]) == 1))
print('DIV1 digits', ok1, 'final', okf, 'lsb set', okl, 'tof', tb - ta, 'sign garbage', s.sign_any())
s.run(cut2); tc = s.mean_toffoli()
ok2 = all(np.array_equal(s.wire(dv.Rg2[t + 2]), S2[i].astype(np.int64)) for i, t in enumerate(range(17, -1, -1)))
okf2 = np.array_equal(s.wire(dv.Rg2[1]), S2[-1].astype(np.int64)); okz = bool(np.all(s.wire(dv.Rg2[0]) == 0))
print('DIV2 digits', ok2, 'final', okf2, 'slot zero', okz, 'tof', tc - tb, 'sign garbage', s.sign_any())
s.run(cut3); td = s.mean_toffoli(); print('DIV2 undo tof', td - tc)
s.run(cut4); te = s.mean_toffoli(); print('DIV1 undo tof', te - td)
s.run()
print('x restored', s.bs.x_restored(), 'clean', s.bs.scratch_clean(), 'sign', s.sign_any(), 'total', s.mean_toffoli(), f'{time.time()-t0:.1f}s')
