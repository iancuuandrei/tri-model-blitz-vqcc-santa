# SPDX-License-Identifier: Apache-2.0
"""Search jointly reversible digit coordinates at the front and back of END."""
from prefix65 import rows
from wildplanes import tryone,gaps,grow
from time_span import Lin,pack
from common import *
from itertools import combinations
def entries(side):
    if side=='post9':
        from head65 import cells
        v,_,_,s=cells(10)
        z={'q'+str(15+j): (v>>j)&1 for j in range(7)}
        z.update({'w'+str(i+9):sig for i,sig in s.items()})
    else:z=rows()
    if side=='pre':
        X=['q21','q20','q19','q18','q17','w22']
        Y=['w23','w24','w25']
    elif side=='post':
        X=['q17','w20','w21','w22','w23','w24','w25']
        Y=['q18','q19','q20','q21']
    elif side=='post9':
        X=['q16','q17','w19','w20','w21','w22','w23','w24','w25']
        Y=['q18','q19','q20','q21']
    elif side=='direct':
        X=['q15','q16','q17','q18','q19','q20','q21','w21','w22']
        Y=['w23','w24','w25']
    a=sum(z[t]<<i for i,t in enumerate(X));b=sum(z[t]<<i for i,t in enumerate(Y))
    k,j,z=np.unique(a,return_index=True,return_inverse=True)
    assert np.array_equal(b[j][z],b)
    return X,Y,k,b[j]
def vectors(B):
    t=[B[i]for i in range(len(B))]
    return t
def deg(x,y,n):
    L=Lin(len(x),True);cols=[pack(x>>j&1)for j in range(n)]
    for d in range(7):
        for r in combinations(range(n),d):
            v=(1<<len(x))-1
            for i in r:v&=cols[i]
            L.add(v,r)
        sol=L.answer(pack(y))
        if sol is not None:return d,len(sol)
    return 7,999
def run():
    doc={}
    for side in ('pre','post','post9','direct'):
        X,Y,k,b=entries(side)
        data={};n=len(X);print(side,len(k),X,Y,flush=True)
        for m in range(1,1<<len(Y)):
            y=np.bitwise_count(b&m).astype(I)&1
            a=deg(k,y,n)
            K=gaps(n,k,y);D=set(t[0]for t in K)
            projections=[]
            for d in (min(3,n-5),min(2,n-5),1):
                for V in grow(D,d):
                    p=tryone(k,y,n,V)
                    if p is not None:projections.append(p)
                if projections:break
            data[m]=dict(degree=a[0],directions=len(D),projections=projections)
            if side in ('pre','post')or projections or a[0]<=3:
                print(m,a,len(D),len(projections),[(r['weight'],r['degree'],len(r['quad']))for r in projections[:4]],flush=True)
        doc[side]=dict(X=X,Y=Y,care=len(k),results=data)
    write('wildorder',dict(order=doc))
if __name__=='__main__':run()
