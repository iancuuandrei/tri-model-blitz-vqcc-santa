# SPDX-License-Identifier: Apache-2.0
"""Synthesize a quadratic output on a triangular system of internal products."""
from core import *
from logic import factors
from prefix import compact,solve
from itertools import combinations
from vendor import imodel as M
from oracle import words
import json
# Factor bases converted from the two 6-variable SAT cofactors in Neon T12.
# The seven coordinates are folded U14..18, U7 and carry parity.
BASES=[
 [([0,3,6],[0,6]),([1,4,6],[0,2,3,7])],
 [([3],[1,2,6]),([0,2,6],[0,2]),([6],[1,2,4]),([0,1,3],[3,9])]
]
def derive():
    truth=np.full(128,-1)
    for i in range(1,M.MAX_X+1,125000):
        x=np.arange(i,min(M.MAX_X+1,i+125000),dtype=np.int64)
        _,_,p,u,_,_=words(x,'root')
        C=(u>>8)-(p>>7)
        addr=((u^(u>>24))>>14)|((u>>7&1)<<5)|((C&1)<<6)
        y=(C>>1)&1
        assert np.all((truth[addr]==-1)|(truth[addr]==y))
        truth[addr]=y
        assert np.all(truth[addr]==y)
    return truth
def proj(w,key):
    return np.bitwise_xor.reduce([w[j] for j in key],axis=0)
def solve_part(truth,j):
    idx=np.flatnonzero((truth>=0)&((np.arange(128)>>5&1)==j))
    w=[(idx>>i)&1 for i in range(7)]
    for a,b in BASES[j]:w.append(proj(w,a)&proj(w,b))
    n=len(w)
    X,Y,One=compact(w,truth[idx])
    # Lift the truth table by the internal-product columns, then solve the
    # remaining degree-two system. Search the nullspace for minimum rank.
    columns=[()]+[(i,) for i in range(n) if i!=5]+[(i,k) for i,k in combinations(range(n),2) if 5 not in (i,k)]
    basis={};dependencies=[]
    for k,item in enumerate(columns):
        d=One;code=1<<k
        for b in item:d&=X[b]
        while d:
            h=d.bit_length()-1
            if h not in basis:basis[h]=(d,code);break
            a,b=basis[h];d^=a;code^=b
        if not d:dependencies.append(code)
    code=0
    while Y:
        a,b=basis[Y.bit_length()-1];Y^=a;code^=b
    best=999
    for i in range(1<<min(17,len(dependencies))):
        if i:code^=dependencies[(i&-i).bit_length()-1]
        l,prod=factors([t for k,t in enumerate(columns) if code>>k&1])
        if len(prod)<best:
            best=len(prod);out=dict(hidden=BASES[j],linear=l,products=prod)
            if best<=2:break
    print(j,len(idx),len(dependencies),best,out,flush=True)
    return out
if __name__=='__main__':
    (ROOT/'tmp').mkdir(exist_ok=True)
    tt=derive()
    out=[solve_part(tt,j) for j in range(2)]
    (ROOT/'tmp/residue.json').write_text(json.dumps(out,indent=2)+'\n')
