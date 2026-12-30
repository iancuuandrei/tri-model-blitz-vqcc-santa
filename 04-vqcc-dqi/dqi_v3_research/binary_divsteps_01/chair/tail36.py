# SPDX-License-Identifier: Apache-2.0
"""Search all full-width overwrites of a terminal sequence.
The allowed 12-dimensional subspaces of the 13-dimensional extension
are hyperplanes containing the required controls and residual state.
The functional must take the value one on g, so projection onto
current coordinates is invertible. No signs assumed free."""
from diag36 import *
from itertools import permutations
def hypers(cur,req,g):
    pre=cur+[g]
    q=extend(req,[g])
    if len(q)==len(req):return
    f=extend(q,cur)[len(q):]
    for mask in range(1<<len(f)):
        yield req+[a^(g if mask>>i&1 else 0) for i,a in enumerate(f)]
def build_step(cur,need,a,b,g,limit=12):
    pre=cur+[g]
    if len(cur)<limit:
        M=pre
    else:
        temp=extend(need,[a,b])
        if len(extend(temp,[g]))==len(temp):return
        M=extend(temp+[g],cur)
        assert len(M)==len(cur)+1
        M.remove(g)
    tgt,terms=paychain(need,M)
    if len(tgt)!=len(M):return
    B=matrix(pre)
    post=[solve(B,x) for x in tgt]
    assert any(v>>len(cur) for v in post)
    if len(cur)==limit:
        assert len(pivots([m&((1<<len(cur))-1) for m in post]))==limit
    ac,bc=solve(B,a),solve(B,b)
    return dict(a=ac,b=bc,update=post,erase=terms,append=len(cur)<limit)
def prefix(w,seq):
    pairs,out,sig,_=shortened(w)
    (peak,order,s),state,n=graph(pairs,out)
    assert peak==12
    I=0;needs=[];ops=[]
    for i in seq:
        a,b=[ls(sig,x) for x in pairs[i]]
        I|=1<<i
        need=[ls(sig,z) for z in state(I)] if I+1!=1<<len(pairs) else list(Y)
        if len(pivots(need+[a,b]))>12:return
        needs.append(need);ops.append((a,b,a&b))
    cur=X.copy();plan=[]
    for j in range(11):
        a,b,g=ops[j];need=needs[j]
        step=build_step(cur,need,a,b,g)
        if not step:return
        plan.append(step);cur=need
    return cur,plan,ops,needs
def search(w,seq,stats):
    res=prefix(w,seq)
    if not res:return
    frozen,plan,ops,needs=res
    assert len(frozen)==12
    @cache
    def search0(i,V):
        cur=list(V)
        a,b,g=ops[i];need=needs[i];req=extend(need,[a,b])
        assert all(not reduce_by(matrix(cur),z)[0] for z in (a,b))
        assert len(extend(cur+[g],req))==13
        stats['step'+str(i)]+=1
        if i==14:
            all0,terms=paychain(Y,cur+[g])
            stats['pay'+str(len(all0))]+=1
            if len(extend(all0,req))>len(all0):return
        for new in hypers(cur,req,g):
            if i==14:
                tgt,terms=paychain(Y,new)
                stats['final'+str(len(tgt))]+=1
                if len(tgt)!=12:continue
                suffix=[]
            else:
                tgt=list(canonical(new));terms=[]
                suffix=search0(i+1,tuple(tgt))
                if suffix is None:continue
            B=matrix(cur+[g])
            row=dict(a=solve(B,a),b=solve(B,b),update=[solve(B,x) for x in tgt],
                   append=False,erase=terms)
            return [row]+suffix
    v=search0(11,tuple(frozen))
    if v:return plan+v
def main():
    stats=Counter()
    for ix,w in enumerate(narrow()):
        for c in permutations([9,10,11]):
            for d in permutations([12,13,14]):
                order=list(range(9))+list(c)+list(d)
                ans=search(w,order,stats)
                if ans:
                    print('VERIFIED hit!',ix,order,stats,flush=True)
                    save('tail',dict(w=w,index=ix,order=order,plan=ans,stats=stats),scope='Narrow 15-gate schedule to test physically.')
                    return
            print('VERIFIED',ix,c,stats,flush=True)
            if '--fast' in sys.argv:break
    save('tail',dict(stats=stats,plan=None),scope='Only a fixed family of narrow terminal overwrites tested.')
if __name__=='__main__':main()
