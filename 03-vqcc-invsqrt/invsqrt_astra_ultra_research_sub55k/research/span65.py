# SPDX-License-Identifier: Apache-2.0
"""Search all linear choices of HMR bases at the NORM terminal cut.
Search backward from the empty survivor space. At each state, saturate the
free extension with all linearly independent labels having a quadratic
repair, and then branch over kernels augmented by one adjacent-pair CCZ."""
from clean65 import *
def ones(b):
    while b:
        j=(b&-b).bit_length()-1;yield j;b^=1<<j
def ev(rows,q):
    y=0
    for j in ones(q):y^=rows[j]
    return y
def gs(B):
    v={}
    for z in B:
        for i in sorted(v,reverse=True):
            if z>>i&1:z^=v[i]
        if z:
            p=z.bit_length()-1
            for i,t in v.items():
                if t>>p&1:v[i]=t^z
            v[p]=z
    return tuple(v[k]for k in sorted(v,reverse=True))
def product_space(V,J,U,R):
    L=Lin(0)
    for t,b in enumerate(V):
        L.add(ev(J,b))
        for j in range(len(U[0])):
            m=0
            for s in ones(b):m^=U[s][j]
            L.add(m)
        for a in V[:t]:L.add(ev([ev(row,a)for row in R],b))
    return L.b
def subset(V,W):return len(V)<=len(W) and gs(V+W)==W
def solve_step(V,L,J,CC=()):
    r={p:(v,0)for p,v in L.items()}
    for j,t in enumerate(CC):
        mask=(1<<(len(J)+j))
        while t:
            p=t.bit_length()
            if p not in r:r[p]=(t,mask);break
            v,m=r[p];t^=v;mask^=m
    out=[]
    for j,t in enumerate(J):
        mask=1<<j
        while t:
            p=t.bit_length()
            if p not in r:r[p]=(t,mask);break
            v,m=r[p];t^=v;mask^=m
        else:
            d=mask&((1<<len(J))-1)
            if not subset((d,),V):out.append((d,mask>>len(J)))
    return out
def span(extra=0):
    x,X,names,W,J,U,R,C=compress();n=len(J)
    def show(u):return '+'.join(names[j]for j in ones(u))
    def closure(V,steps):
        while True:
            L=product_space(V,J,U,R)
            vals=solve_step(V,L,J)
            if not vals:return V,steps,L
            VV=gs(V+tuple(q[0]for q in vals))
            assert len(VV)>len(V)
            for d,m in vals:
                if not subset((d,),V):
                    steps=steps+[(show(d),())];V=gs(V+(d,))
    live={():[]};seen=set();summary=[];wins=[]
    for cost in range(6):
        nxt={};closed={}
        for V,v in live.items():
            B,steps,L=closure(V,v)
            if B in closed or B in seen:continue
            closed[B]=steps
            if len(B)==n:
                wins.append(steps);break
            for k,row in enumerate(C):
                keys=[row[0]]+[ev(row[1:],q) for q in B]
                rr=solve_step(B,L,J,keys)
                for d,a in rr:
                    assert a
                    V1=gs(B+(d,))
                    if V1 in nxt:continue
                    nxt[V1]=steps+[(show(d),(k,a&1,show(ev(B,a>>1))))]
        seen.update(closed)
        hist=Counter(len(b)for b in closed)
        summary.append(dict(cost=cost,states=len(closed),next=len(nxt),sizes=hist,
           forms=[list(map(show,b))for b in list(closed)[:20]]))
        print(cost,len(closed),hist,len(nxt),summary[-1]['forms'][:2],flush=True)
        if wins or not nxt:break
        live=nxt
    write('span65',dict(N=len(x),key=names,levels=summary,win=wins))
if __name__=='__main__':span()
