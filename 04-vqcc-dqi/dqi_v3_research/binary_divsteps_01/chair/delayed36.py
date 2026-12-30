# SPDX-License-Identifier: Apache-2.0
"""Retire garbage using the *later* norm that a closing already rebuilds.
Synthesize per-bit corrections against the live signals and Q(input).
Verify each coefficient. No need for access to input at measure time."""
from recover36 import *
def q2(xs):return list(xs)+[a&b for a,b in combinations(xs,2)]
def repay(rows,whole,late):
    full=list(rows);terms=[]
    while len(full)<len(whole):
        low=q2(full);all0=low+list(late)
        m=len(all0);d=matrix(all0);choices=[]
        for i,x in enumerate(whole):
            r,u=reduce_by(d,x)
            if r:
                d[r.bit_length()-1]=(r,u^(1<<(m+i)))
                continue
            u&=(1<<m)-1
            q=u&~((1<<len(full))-1)
            y=ls(all0,q)
            if len(pivots(full+[y]))==len(full):continue
            local=q&((1<<len(low))-1);debt=q>>len(low)
            choices.append(((debt>>6).bit_count(),q.bit_count(),y,local,debt))
        if not choices:break
        _,_,y,im,later=min(choices)
        full.append(y);terms.append([im,later])
    return full,terms
def audit(order,w):
    pairs,out,sig,_=shortened(w)
    (peak,seq,s),state,n=graph(pairs,out)
    assert peak==12
    I=0;needs=[];ops=[]
    for i in order:
        a,b=[ls(sig,x) for x in pairs[i]]
        I|=1<<i
        need=[ls(sig,z) for z in state(I)] if I+1!=1<<len(pairs) else list(Y)
        if len(pivots(need+[a,b]))>12:return
        needs.append(need);ops.append((a,b,a&b))
    cur=list(X);plan=[];orig=[]
    for idx,((a,b,g),need) in enumerate(zip(ops,needs)):
        pre=cur+[g];M=pre
        append=len(cur)<12
        if not append:
            T=extend(need,[a,b])
            if not reduce_by(matrix(T),g)[0]:return
            M=extend(T+[g],cur);M.remove(g)
        tgt,terms=repay(need,M,q2(X))
        if len(tgt)!=len(M):return
        B=matrix(pre);post=[solve(B,x) for x in tgt]
        assert any(z>>len(cur) for z in post)
        assert len(pivots([m&((1<<len(cur))-1) for m in post]))==len(cur)
        plan.append(dict(a=solve(B,a),b=solve(B,b),update=post,
            erase=[k for k,t in terms],later=[t for k,t in terms],append=append))
        cur=need;orig.extend(t>>6 for k,t in terms)
    assert cur==Y and len(plan)==15
    return (len(pivots(orig)),sum(t.bit_count() for t in orig)),plan
def run():
    data=Counter();best=None;choices=[]
    for i,w in enumerate(narrow()):
        for c in permutations([9,10,11]):
            for d in permutations([12,13,14]):
                order=list(range(9))+list(c)+list(d)
                ans=audit(order,w)
                if ans:
                    priority,plan=ans
                    data[str(priority[0])]+=1
                    if best is None or priority<best:
                        best=priority
                        choices.append(dict(w=w,ix=i,order=order,plan=plan,
                             late_dimension=priority[0],late_quadratic_bits=priority[1]))
                else:data['reject']+=1
            if '--fast' in sys.argv:break
    print('VERIFIED',data,best)
    assert best is not None
    print('VERIFIED',choices[-1],flush=True)
    return dict(census=data,best=choices[-1])
if __name__=='__main__':save('delayed',run(),scope='In-place GF64 leaf with future quadratic correction on the same input word. Needs a reconstructed norm. Only a symbolic schedule here, physical replay separate.')
