# SPDX-License-Identifier: Apache-2.0
"""With this file next to the generator modules, test the 2-bit DIV2-only scale code.
A negative margin on a necessary subset is sufficient for rejection.
"""
import sys
from pathlib import Path
src=Path(__file__).resolve().parents[1]/'src'
if src.exists():sys.path.insert(0,str(src))
import numpy as np
from itertools import permutations,product
from numeric import M,main,frontend,reference
from hsearch import spec
from angles import WITNESS
from router import observable
from scipy.optimize import linprog
import json
def screen():
    x=np.array(sorted(set(range(1,256))|set(WITNESS)|{2**i+j for i in range(8,22) for j in range(-2,3)}),np.int64)
    k,n,q,dr=M.norm_root(x)
    sig,r=M.div1(q,dr)
    D=M.div2_dividend(sig,k*0)
    target,tol=reference(x)
    codes={}
    for i in (8,9,10):
        state=sorted(set(D[k==i]&3));codes[i]={}
        for p in permutations(range(4)):
            if any(p[a]==a for a in state):continue
            val=tuple(int(p[d]) for d in D[k==i]&3)
            codes[i].setdefault(val,p)
    joined=[]
    for a,b,c in product(*[codes[i] for i in (8,9,10)]):
        trial=D.copy();trial[:63]=(D[:63]&~3)+np.array(c+b+a)
        if len(np.unique(trial[:255]+(q[:255]<<18)))!=255:continue
        z,V=M.div2(q,trial)
        _,p=M.quotient(z)
        joined.append(((codes[8][a],codes[9][b],codes[10][c]),p))
    print(json.dumps(dict(subset=len(x),permutations=[len(v) for v in codes.values()],admissible=len(joined))))
    for bias in (-3,-4,-5,-6):
        h=spec(8,13,4,bias,0)
        bounds=[]
        for code,p in joined:
            u=2*p+h[(p>>7)+2048]
            if ((u< -524288)|(u>=524288)|((p^u)<0)).any():
                bounds.append(dict(permutations=code,wrapped=True));continue
            y,_=main(q,u)
            w=observable(y,k)
            e=((w.astype(np.uint64)<<28)-target).view(np.int64)
            assert np.max(np.abs(e))<2**53
            A=np.column_stack([w[:,None]>>np.arange(33)&1,np.ones(len(x))])
            mat=np.column_stack([np.vstack([A,-A]),np.ones(2*len(x))])
            b=np.r_[tol-e,tol+e]/(1<<28)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                sol=linprog(np.r_[np.zeros(34),-1.0],A_ub=mat,b_ub=b,bounds=(None,None),
                    method='highs-ds',options={'threads':1,'parallel':False})
            assert sol.success
            dual=-sol.ineqlin.marginals
            assert np.max(np.abs(dual@mat-np.r_[np.zeros(34),1]))<1e-6
            bounds.append(dict(permutations=code,upper_units=float(-sol.fun*(1<<28))))
        print(json.dumps(dict(bias=bias,best_subdomain_upper=max(v.get('upper_units',-1e18) for v in bounds),
                              wrapped=sum(int('wrapped' in v) for v in bounds),bounds=bounds)),flush=True)
if __name__=='__main__':screen()
