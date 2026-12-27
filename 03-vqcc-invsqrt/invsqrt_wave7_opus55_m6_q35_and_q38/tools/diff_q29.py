import sys, time, numpy as np
sys.path.insert(0,'tools')
from common import *
import foldlab as F
ops, header, xq, nq = load('stage1/champ39.kmx')
fold=(2505, ['CX q35 q29','CX q29 q35','X q35'])
U=int(sys.argv[1]) if len(sys.argv)>1 else 16214
unfold=(U, ['X q35','CX q29 q35','CX q35 q29'])
new, marks = F.build(ops, fold, unfold)
# map orig index -> new index: count insertions before
def newidx(orig):
    # number of inserted ops strictly before orig position (inserted at positions <= orig are placed before op orig)
    cnt=0
    for pos,n_ in [(415,3),(2505,3),(6904,3),(7507,3),(U,3),(20641,3)]:
        if pos<=orig: cnt+=n_
    return orig+cnt
cuts=[int(c) for c in sys.argv[2:]] if len(sys.argv)>2 else [2504, 2600, 3300, 4081, 4083, 4900, 6904, 7507, 13000, 16214]
A={}
def ona(i,s): A[i]=np.array([vals(s,w) for w in range(nq)])
so=B.BitSim(ops, num_qubits=nq, x_qubits=xq, outcome='zero'); so.run(None, cuts, ona)
Bv={}
nc=[newidx(c) for c in cuts]
def onb(i,s): Bv[i]=np.array([vals(s,w) for w in range(nq)])
sim=F.run(new, marks, nq, xq, 'zero', probes=nc, on_probe=onb)
for c,n_ in zip(cuts,nc):
    d=A[c]^Bv[n_]
    rows=np.where(d.any(0))[0]
    wires=np.where(d.any(1))[0]
    print(f'orig {c}: differing rows {len(rows)} (all k3? {bool(np.all(K3[rows])) if len(rows) else None}) wires {list(wires)}; k3 rows differing {int(d[:,K3].any(0).sum())}')
