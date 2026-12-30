# SPDX-License-Identifier: Apache-2.0
"""Attempt one product after the last triplet, to bring a payable
quadratic in the output into the surviving linear span."""
from planes36 import *
def ends(quick=False):
    for ix,w in enumerate(narrow()):
        for c in permutations([9,10,11]):
            for d in permutations([12,13,14]):
                order=list(range(9))+list(c)+list(d)
                res=prefix(w,order)
                if not res:continue
                frozen,plan,ops,needs=res
                def gen(i,V):
                    a,b,g=ops[i];req=extend(needs[i],[a,b])
                    if i==14:
                        yield list(V),req,[]
                        return
                    B=matrix(V+[g])
                    for new in hypers(V,req,g):
                        step=dict(a=solve(B,a),b=solve(B,b),update=[solve(B,x) for x in new],
                                  append=False,erase=[])
                        for U,req,ss in gen(i+1,new):
                            yield U,req,[step]+ss
                for V,req,ss in gen(11,frozen):
                    yield w,order,plan+ss,ops[14],V,req
            if quick:break
def extend_step(cur,a,b,V,terms=()):
    assert len(V)==len(cur)==12
    d=matrix(cur+[a&b])
    assert len(d)==13
    step=dict(a=solve(d,a),b=solve(d,b),update=[solve(d,x) for x in V],
                   append=False,erase=terms)
    assert len(pivots([m&4095 for m in step['update']]))==12
    return step
def rels(big,small):
    rem=[reduce_by(matrix(small),v)[0] for v in big]
    piv=[0]*64
    for j,d in enumerate(rem):
        while d:
            k=(d&-d).bit_length()-1
            piv[k]|=1<<j;d^=1<<k
    vv=pivots(piv)
    assert len(vv)==len(big)-len(small)
    return vv
def plus():
    stat=Counter();seen=set();ends0=set()
    P=read(ROOT/'receipts/planes.json')['VERIFIED']
    L=P['lower']
    candidates=[(list(f['V']),f['pairs']) for f in P['bases'] if len(f['V'])==17]
    for w,order,plan,(a,b,g),cur,req in ends('--fast' in sys.argv):
        assert len(plan)==14
        pre=cur+[g]
        key=canonical(pre),canonical(req)
        if key in seen:continue
        seen.add(key);stat['prefix']+=1
        assert len(extend(L,pre))==len(L)+7
        idx=next(i for i,(V,_) in enumerate(candidates) if len(extend(V,pre))==17)
        V,terms=candidates[idx];masks=rels(V,pre);d=matrix(L+pre)
        for u,v,ind in terms:
            if any(((u&mask).bit_count()|(v&mask).bit_count())&1 for mask in masks):continue
            stat['planes']+=1
            x,y=ls(V,u),ls(V,v);z=x&y
            r,t=reduce_by(d,z)
            if r:continue
            h=ls(pre,t>>len(L));f=z^h
            if not f or len(extend(Y,[x,y,h]))==len(extend(Y,[x,y])):continue
            stat['reduced']+=1
            R=extend(req,[x,y,h])
            for new in hypers(cur,R,g):
                assert len(new)==12
                key2=canonical(new),canonical([x,y])
                if key2 in ends0:continue
                ends0.add(key2)
                stat['supports']+=1
                H=extend(Y,[x,y,f])
                if len(H)!=9:continue
                whole,pays=paychain(Y,new+[z])
                stat['all'+str(len(whole))]+=1
                if len(extend(whole,H))>len(whole) or len(whole)<12:continue
                for last in hypers(new,H,z):
                    tgt,erase=paychain(Y,last)
                    stat['depth'+str(len(tgt))]+=1
                    if len(tgt)==12:
                        m=plan+[extend_step(cur,a,b,new),extend_step(new,x,y,tgt,erase)]
                        print('VERIFIED found',stat,flush=True)
                        return dict(stats=stat,w=w,order=order,plan=m)
        if len(seen)%200==0:print('VERIFIED progress',stat,flush=True)
    print('VERIFIED finish',stat)
    return dict(stats=stat,plan=None)
if __name__=='__main__':save('anchor',plus(),scope='One extra terminal product under a restricted 12-wire schedule, before physical audit.')
