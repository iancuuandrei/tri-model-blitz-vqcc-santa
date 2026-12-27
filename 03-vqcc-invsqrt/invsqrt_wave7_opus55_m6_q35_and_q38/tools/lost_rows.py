import sys, numpy as np
sys.path.insert(0,'tools')
from common import B, load
from mirror_scan import states, ROWS, K3R
ops, header, xq, nq = load(sys.argv[1])
C=int(sys.argv[2]); w=int(sys.argv[3])
cuts=[int(c) for c in sys.argv[4].split(',')]
base,_=states(ops,nq,xq,cuts)
pert,_=states(ops,nq,xq,cuts,inject=(C,w))
for c in cuts:
    d=base[c]^pert[c]
    rows=B.unpack_bits(np.bitwise_or.reduce(d,axis=0),len(ROWS))
    lost=ROWS[K3R & ~rows]
    print(c, 'k3 rows without diff:', list(lost))
