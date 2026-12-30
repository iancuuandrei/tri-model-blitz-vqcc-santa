# SPDX-License-Identifier: Apache-2.0
"""Fold the cubic directly into an integer sum of linear parities."""
from env35 import *
from itertools import combinations
from recovery_fit import matrix
from scipy.optimize import linprog,milp,LinearConstraint,Bounds
def blocks(mode='allowed',lim=1):
    t,q,c=specs();g=delta(t)
    arr=np.load(ROOT/(mode+'.npy'))
    mid=arr.shape[1]//2
    allow=arr>=lim
    assert np.all(allow[:,mid])
    lo=g-np.sum(np.cumprod(allow[:,:mid][:,::-1],1),1)
    hi=g+np.sum(np.cumprod(allow[:,mid+1:],1),1)
    z=[None,(t<0).astype(np.int64)]+[((~t)>>(14-i))&1 for i in range(2,15)]
    D=sum((z[i]^z[j])<<(16-i-j)for i,j in combinations(range(1,15),2) if i+j<=16)
    assert np.array_equal((16383-D+2*c)//4,g)
    return t,g,lo,hi,D
def bounds(n,mode='allowed',lim=1):
    t,g,lo,hi,D=blocks(mode,lim)
    key=(t&16383)>>(14-n)
    L=np.full(1<<n,-(1<<25),np.int64);R=-L
    np.maximum.at(L,key,4*lo-16383+D)
    np.minimum.at(R,key,4*(hi+1)-1-16383+D)
    return L,R
def basis(n,deg):return [z for i in range(deg+1)for z in combinations(range(n),i)]
def search(n=8,deg=3,mode='allowed',minsl=1,timeout=10):
    L,R=bounds(n,mode,minsl)
    if np.min(R-L)<0:
        print(n,deg,'empty cells',sum(R<L),flush=True);return
    terms=basis(n,deg);mat=matrix(np.arange(1<<n),terms);k=mat.shape[1]
    result=linprog(np.r_[np.zeros(k),[1.]],A_ub=np.c_[np.r_[mat,-mat],-np.ones(2*len(L))],b_ub=np.r_[R+1.,-L],bounds=(None,None),options=dict(threads=1))
    print(mode,n,deg,'inflation',round(result.fun,5),'exact',sum(L==R),'rank',k,flush=True)
    if result.fun>=-1e-8:return
    for exp in [0,1,2]:
        A=mat[:,1:];mult=1<<exp
        # Each chosen coefficient is a signed power of two. Approximate
        # the resulting number of nonzero operands by the l1 norm first.
        y=result.x[:-1]*mult
        ub=np.ceil(y)+1;lb=np.floor(y)-1
        z=milp(np.zeros(k),integrality=np.ones(k),bounds=Bounds(lb,ub),constraints=LinearConstraint(mat,L*mult,(R+1)*mult-1),
            options={'time_limit':timeout,'threads':1})
        print('exp',exp,z.message,flush=True)
        if z.x is not None:
            v=np.rint(z.x).astype(np.int64)
            assert np.all((mat@v>=L*mult)&(mat@v<(R+1)*mult))
            save('curve_'+mode+'_'+str(n)+'_'+str(deg)+'_'+str(minsl)+'.json',dict(weights=v.tolist(),terms=terms,b=exp+2,n=n))
            return
if __name__=='__main__':
    for mode in ('allowed','unfrozen'):
        for n in (7,8,9):
            for d in (3,4):
                search(n,d,mode,timeout=4)

