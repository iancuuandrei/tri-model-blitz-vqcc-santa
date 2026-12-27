import numpy as np
d=np.load('../chem_astra_fullxor_sub3200/guarded.npz')
W=d['angle_words'].copy(); A=1219
lsb=(W&1).astype(np.int64)
# For CODED loader k, check LSB delta = P(h)^Q(l)
for k in [2,3,1,5]:
    for j in range(5):
        x=(lsb[:,5*k+j]^lsb[:,5*k+j-5])[:1216].reshape(76,16)
        Q=x[0]; P=x[:,0]^x[0,0]
        res=x^Q[None,:]^P[:,None]
        print(k,j,'residual',int(res.sum()),'Q',''.join(map(str,Q)),'P ones',int(P.sum()))
# Is LSB of each word position itself structured?  check LSB(w_i) mixed rank individually
import sys; sys.path.insert(0,'eg')
from gf2 import rank_of
def mixed1(col):
    x=col[:1216].reshape(76,16); x=x^x[:,:1]^x[:1]^x[:1,:1]
    return int.from_bytes(np.packbits(x[1:,1:].ravel().astype(np.uint8),bitorder='little').tobytes(),'little')
cols=[mixed1(lsb[:,i]) for i in range(75)]
print('rank of LSB(w_i) mixed over all 75 positions', rank_of(cols))
for grp in [range(0,5),range(5,10),range(10,15),range(15,20)]:
    print(list(grp), rank_of([cols[i] for i in grp]))
# relations: which positions have equal mixed LSB
from collections import defaultdict
dd=defaultdict(list)
for i,c in enumerate(cols): dd[c].append(i)
print([v for v in dd.values() if len(v)>1][:40])
