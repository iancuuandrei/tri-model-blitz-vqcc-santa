# SPDX-License-Identifier: Apache-2.0
"""Exact post-gate HMR retirement and liveness test on a truth table.
An input sign vector can be passed to the original parent. Only these
six linear bits are deferred; all products must be paid on live wires."""
from live36 import *
def extend(span,extra):
    d=matrix(span)
    out=list(span)
    for x in extra:
        r,_=reduce_by(d,x)
        if r:d[r.bit_length()-1]=r,0;out.append(x)
    return out
def powers(rows):return list(rows)+[a&b for a,b in combinations(rows,2)]+list(X)
def paychain(v,pre,native=True):
    full=list(v);terms=[]
    while len(full)<len(pre):
        pol=powers(full)
        if not native:pol=pol[:-6]
        d=matrix(pol)
        a=len(pol)
        found=False
        for i,x in enumerate(pre):
            r,u=reduce_by(d,x)
            if r:d[r.bit_length()-1]=(r,u^(1<<(a+i)));continue
            u&=(1<<a)-1
            q=u&~((1<<len(full))-1)
            if not q:continue
            y=ls(pol,q)
            if len(pivots(full+[y]))==len(full):continue
            full.append(y);terms.append(q)
            found=True;break
        if not found:break
    return full,terms
def try_step(cur,need,a,b,g,limit,keep=(),credit=True):
    # cur and need are bit-vectors of truth functions.
    # Information about p=g=a*b may be mixed directly into an
    # existing wire whenever its projection is invertible.
    assert g==a&b
    pre=list(cur)
    if len(cur)<limit:
        pre.append(g)
        M=pre
    else:
        temp=extend(need,[a,b,*keep])
        d=matrix(temp)
        if not reduce_by(d,g)[0]:return
        M=extend(temp+[g],cur)
        assert len(M)==len(cur)+1
        M.remove(g)
        pre.append(g)
    tgt,terms=paychain(need,M,credit)
    if len(tgt)!=len(M):return
    B=matrix(pre)
    post=[solve(B,x) for x in tgt]
    taps=[i for i,x in enumerate(post) if x>>len(cur)]
    assert taps
    if len(cur)==limit:
        assert len(pivots([m&((1<<len(cur))-1) for m in post]))==limit
    ac,bc=solve(B,a),solve(B,b)
    return dict(a=ac,b=bc,update=post,erase=terms,append=len(cur)<limit)
def schedule_candidate(w,limit,native=True,keep=()):
    gates,out,signals,order=shortened(w)
    (peak,seq,steps),states,_=graph(gates,out)
    if peak>limit:return peak,-1,[]
    current=X.copy();plan=[];I=0
    for pos,i in enumerate(seq):
        a,b=[ls(signals,t) for t in gates[i]];g=a&b
        I|=1<<i
        need=[ls(signals,z) for z in states(I)] if pos+1<len(seq) else Y
        need=extend(need,keep)
        if len(need)>limit:return peak,pos,plan
        step=try_step(current,need,a,b,g,limit,credit=native)
        if not step:return peak,pos,plan
        plan.append(step);current=need
    return peak,len(plan),plan
if __name__=='__main__':
    hist=Counter();examples={}
    ws=witnesses()
    for ix in [39,304,0,3,155,1661]:
        w=ws[ix]
        for lim in range(13,22):
            p,ok,steps=schedule_candidate(w,lim,False,X)
            hist[ix,lim]=ok
    for i in [39,304,0,3,155,1661]:print(i,[hist[i,l] for l in range(13,22)])
