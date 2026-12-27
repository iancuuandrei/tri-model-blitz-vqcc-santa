import sys, os, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'gen')); sys.path.insert(0, os.path.join(HERE, '..', 'model')); sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
import numpy as np
from kit import Circ, Sim, set_reg
import stage_main as SM, xag_emit as XE, xagsyn as X
import chain7 as M
from t_main import load_frames
x = M.xs_all(); n, k = M.norm(x); Q, d, delta = M.root(n)
S1 = M.div1(delta, d, F1=20); V = M.div2_dividend(S1); S2 = M.div2(V, d, F2=20)
P2 = M.P_from(S2); Cf = M.ho_ideal_C(P2)
Nreg = np.round(P2 + Cf).astype(np.int64)
A = (d >> 1) & 127
NQ = 64
c = Circ(NQ, nx=22)
reg21 = list(range(21)); D = list(range(21, 28)); c.free = [w for w in range(NQ) if w >= 28]
fr = load_frames()
ms = SM.MainStage(c, reg21, D, fr, tail_rules=[(0, 0, 0, 1), (1, 0, 0, 1)])
# replicate forward manually with cut points after each row
new = c.alloc(3); ms.new = new
ms.F = {p: reg21[p] for p in range(21)}
for i, w in enumerate(new):
    ms.F[21 + i] = w; c.cx(reg21[20], w)
ms.specs = ms._specs(); ms.debts = []
import rows as R, div7 as DV
cuts = []
framew = {}
for sp in ms.specs[:6]:
    fw = None
    if sp['frame'][0] == 'logic':
        i = sp['frame'][1]
        fw = c.alloc1()
        names, circ = fr[i]['pre']
        temps = c.alloc(circ['k'])
        XE.compute(c, circ, ms._lits(names), fw, temps)
        c.release(temps)
        cuts.append(('frame%d' % i, len(c.ops), fw))
    elif sp['frame'][0] == 'wire':
        fw = sp['frame'][1]
    cin, ops = ms._cin(sp)
    ms._frame_apply(sp, fw, True)
    T, Aop = sp['T'], list(sp['A'])
    if Aop[-1] is not None:
        R._xor_into(c, Aop[-1], T[-1]); Aop[-1] = None
    dd = R.row_add_debt(c, T, Aop, cin)
    ms._frame_apply(sp, fw, True)
    DV._carry_teardown(c, ops)
    cuts.append(('row%d' % sp['t'], len(c.ops), None))
    if sp['frame'][0] == 'logic':
        i = sp['frame'][1]
        names, circ = fr[i]['post']
        temps = c.alloc(circ['k'])
        XE.erase(c, circ, ms._lits(names), fw, temps)
        c.release(temps); c.release([fw])
s = Sim(c, outcome=17)
set_reg(s, reg21, Nreg & ((1 << 21) - 1)); set_reg(s, D, A)
M24 = (1 << 24) - 1
Rt = (1 << 27) + Nreg
regm = Nreg & M24
ys = {}
ti = 0
for name, cut, fw in cuts:
    s.run(cut)
    if name.startswith('frame'):
        i = int(name[5:])
        yi = (Rt < 0).astype(np.int64)  # sign before this row (Rt holds the pre-row remainder)
        got = s.wire(fw)
        print(name, 'frame mismatch', int((got != yi).sum()))
    else:
        t = int(name[3:])
        yi = (Rt < 0).astype(np.int64)
        sgn = 1 - 2 * yi
        Rt = Rt - sgn * (d << t)
        regm = (regm - sgn * (d << t)) & M24
        got = s.reg([ms.F[p] for p in range(24)])
        print(name, 'field mismatch', int((got != regm).sum()))
