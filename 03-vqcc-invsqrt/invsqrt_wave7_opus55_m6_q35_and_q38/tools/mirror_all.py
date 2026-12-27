import sys, numpy as np
sys.path.insert(0,'tools')
from common import B, load
from mirror_scan import states, ROWS, K3R
ops, header, xq, nq = load(sys.argv[1])
C=int(sys.argv[2]); wires=[int(w) for w in sys.argv[3].split(',')]
step=int(sys.argv[4]) if len(sys.argv)>4 else 10
cuts=list(range(C+1, len(ops), step))
base,_=states(ops,nq,xq,cuts)
for w in wires:
    pert,_=states(ops,nq,xq,cuts,inject=(C,w))
    exact=[]; summ=[]
    for c in cuts:
        d=base[c]^pert[c]
        dw=list(np.where(d.any(1))[0])
        if dw==[w] and np.array_equal(B.unpack_bits(d[w],len(ROWS)),K3R): exact.append(c)
        summ.append(len(dw))
    # compress exact into ranges
    rng=[]
    for c in exact:
        if rng and c-rng[-1][1]<=step: rng[-1][1]=c
        else: rng.append([c,c])
    print(f'q{w}: exact-mirror ranges {rng}')
    # print diff-size profile coarse
    prof=[(cuts[i],summ[i]) for i in range(0,len(cuts),max(1,len(cuts)//40))]
    print('   diff-size profile', prof)
