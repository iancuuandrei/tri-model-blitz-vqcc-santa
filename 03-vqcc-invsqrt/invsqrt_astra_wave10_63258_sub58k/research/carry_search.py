# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
S=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(S/'src'),str(S.parent/'invsqrt_wave6_opus55_q36_fusion/release_f4/src/synthesis')]
from minand_struct import solve_cegar,evaluate
from formulae import res_f0,res_d
from oracle import config
from folded import correction
import numpy as np
from scale import cols
def stage(X,g):
    v=list(X)
    for o in g['gates']:
        a,b=[sum(v[i] for i in o[j])&1 for j in ('left','right')]
        v.append(a&b)
    return v
p=np.arange(-262144,262144,dtype=np.int64)
t=p>>7;y=2*p+correction()[t+2048]
keep=(y<524288)&(y>=-524288)&((y^p)>=0)
k=(y>>8)-t
z=cols(((y>>8)^(y>>23))>>6,5)+[y>>7&1,k&1]
keys=sum(x[keep]<<j for j,x in enumerate(z))
for mode in ('base','delta'):
    g,h=(res_d,res_f0) if mode=='base' else (res_f0,res_d)
    pairs={}
    for i in np.unique(keys).tolist():
        X=[i>>j&1 for j in [0,1,2,3,4,6]]
        if mode=='delta' and not i&32:continue
        X1=stage(X,g)
        if mode=='base':X1=X1[:-1]
        A=tuple(X1)
        pairs[A]=evaluate(h,6,X)
    print(mode,len(pairs),len(A),flush=True)
    for n in [2,3]:
        r,l=solve_cegar(pairs,len(A),1,n,'cadical195',allowed={i:set(range(min(2,i))) for i in range(n)})
        print(mode,n,r,l,flush=True)

