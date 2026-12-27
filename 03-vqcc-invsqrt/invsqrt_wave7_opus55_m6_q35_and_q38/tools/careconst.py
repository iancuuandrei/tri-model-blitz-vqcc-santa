import sys, numpy as np
sys.path.insert(0,'tools')
from common import B, load
ops, header, xq, nq = load(sys.argv[1])
lo,hi=int(sys.argv[2]),int(sys.argv[3])
c=np.load('analysis/champ39_const.npy')   # global constancy (all x)
ROWS=np.arange(1,4096)
sim=B.BitSim(ops, rows=ROWS, num_qubits=nq, x_qubits=xq, outcome='zero')
hits={}
def cb(i,s):
    for w in range(nq):
        if w in (23,24,34,35): continue
        if c[i,w]>=0: continue      # globally constant: skip
        v=s.q[w]
        if not v.any(): hits.setdefault((w,0),[]).append(i)
        elif np.array_equal(v,s.valid): hits.setdefault((w,1),[]).append(i)
sim.run(hi, list(range(lo,hi)), cb)
for (w,v),ii in sorted(hits.items(), key=lambda t:t[1][0]):
    rng=[]
    for i in ii:
        if rng and i-rng[-1][1]<=1: rng[-1][1]=i
        else: rng.append([i,i])
    big=[r for r in rng if r[1]-r[0]>=20]
    if big: print(f'q{w} == {v} on care set (varying globally): ranges>=20 {big[:8]}')
