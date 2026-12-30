# SPDX-License-Identifier: Apache-2.0
"""All compatible quotient kernels down to seven coordinates. Identify
projected supports after removing a quadratic in the original coordinates."""
from wildw21 import *
def grow(dirs,r):
    m={0};q=[m]
    for _ in range(r):
        out=set()
        for V in q:
            for a in dirs:
                if a<max(V)or a in V:continue
                T={a^w for w in V}
                if T<=dirs:out.add(tuple(sorted(set(V)|T)))
        q=sorted(out)
        if not q:break
    return q
def quotient(V,n):
    L=Lin(n,True);ts=[]
    for i in sorted(range(1,1<<n),key=int.bit_count):
        if all((i&v).bit_count()%2==0 for v in V)and L.add(i,i)==None:ts.append(i)
    return ts
def tryone(x,y,n,V):
    w=quotient(V,n)
    rows=sum((np.bitwise_count(x&v).astype(I)&1)<<i for i,v in enumerate(w))
    cells,ix,inv=np.unique(rows,return_index=True,return_inverse=True)
    b=[x>>i&1 for i in range(n)]
    G=Lin(len(x),True);terms=[]
    for d in (1,2):
        for item in combinations(range(n),d):
            v=pack(np.bitwise_and.reduce([b[i]for i in item]))
            G.add(v^pack(np.bitwise_and.reduce([b[i]for i in item])[ix][inv]),(item,v))
    sol=G.answer(pack(y^y[ix][inv]))
    if sol is None:return
    q=0
    for t,v in sol:q^=v;terms.append(t)
    h=y^np.unpackbits(np.frombuffer(q.to_bytes((len(x)+7)//8,'little'),np.uint8),bitorder='little')[:len(x)]
    assert np.array_equal(h,h[ix][inv])
    G=Lin(len(ix),True)
    p=len(w)
    for d in range(p+1):
        for item in combinations(range(p),d):
            m=sum(1<<j for j in item)
            G.add(pack((cells&m)==m),item)
        if G.answer(pack(h[ix])) is not None:break
    return dict(kernel=V,projection=w,weight=len(cells),degree=d,quad=terms,care=sum(1<<int(i)for i in cells),truth=sum(1<<int(i)for i in cells[h[ix]!=0]))
def run():
    data={}
    for t in (1,2,3,4,5,6):
        n,x,y=support(t);y=y&1
        g=gaps(n,x,y);D=set(h[0]for h in g)
        K=grow(D,n-7)
        G=[v for V in K if(v:=tryone(x,y,n,V))is not None]
        hist=Counter((k['weight'],k['degree'])for k in G)
        S=grow(D,n-6)
        print(n,len(D),len(K),len(G),len(S),'profiles',hist.most_common(9),flush=True)
        data[t]=dict(dim=n,num_directions=len(D),kernels7=len(K),kernels6=len(S),fits=G)
    write('wildplanes',dict(data=data))
if __name__=='__main__':
    from collections import Counter
    run()
