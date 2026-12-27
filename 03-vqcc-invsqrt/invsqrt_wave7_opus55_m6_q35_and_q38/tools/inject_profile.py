import sys, numpy as np
sys.path.insert(0,'tools')
from common import B, load
from mirror_scan import states, ROWS, K3R
ops, header, xq, nq = load(sys.argv[1])
C=int(sys.argv[2]); w=int(sys.argv[3]); lo=int(sys.argv[4]); hi=int(sys.argv[5]); step=int(sys.argv[6])
cuts=list(range(lo,hi,step))
base,_=states(ops,nq,xq,cuts)
pert,_=states(ops,nq,xq,cuts,inject=(C,w))
prev=None
for c in cuts:
    d=base[c]^pert[c]
    dw=list(np.where(d.any(1))[0])
    rows=int(B.unpack_bits(np.bitwise_or.reduce(d,axis=0),len(ROWS)).sum())
    key=(tuple(dw),rows)
    if key!=prev:
        print(c, 'wires',dw,'rows',rows, '|', ops[c].text if c<len(ops) else '')
        prev=key
