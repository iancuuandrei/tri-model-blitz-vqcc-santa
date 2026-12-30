# SPDX-License-Identifier: Apache-2.0
"""Search for one conditional cubic sign repair after any two retained lift helpers.
Each nontrivial affine factor must restrict the target to a quadratic
on BOTH of its level sets. Use both restrictions to prune the search."""
from lift_phase import *
def try_ccz(X,y):
    # Quotient by the free phase subgroup.
    one=(1<<len(y))-1;F=pack(y)
    x=list(map(pack,X));n=len(x)
    Q=[one]+x+[u&v for u,v in combinations(x,2)]
    if solve(Q,F) is not None:return dict(linear=True)
    A=[0]
    for v in x:A+=[w^v for w in A]
    feasible=[]
    for i,val in enumerate(A):
        if not i or not val or val==one:continue
        if all(solve([q&v for q in Q],F&v) is not None for v in (val,one^val)):feasible.append(i)
    print('candidates',len(feasible),'of',len(A),flush=True)
    # A and B have already been filtered, C is a linear unknown.
    for i,j in combinations(feasible,2):
        X=A[i]&A[j]
        p=solve(Q+[X&v for v in x],F)
        if p is not None:
            k=p>>len(Q);assert k in feasible
            return dict(linear=False,feasible=len(feasible),cubic=[i,j,k],closure=hex(p&((1<<len(Q))-1)))
    return dict(linear=False,feasible=len(feasible),cubic=None)
def phase():
    s,u,k,h,Y=lift_vars(variant(6))
    idx=[0,1,4,5,6,7,8,9,11]
    base=[s[m] for m in idx]
    value={}
    for pair in [(0,2),(2,3),(0,1)]:
        for i in [1,2]:
            r=try_ccz(base+[h[j] for j in pair],Y[i])
            print(pair,i,r,flush=True)
            value[str((pair,i))]=r
    write('ccz_candidates',dict(trials=value))
if __name__=='__main__':phase()
