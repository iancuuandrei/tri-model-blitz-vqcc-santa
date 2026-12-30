# SPDX-License-Identifier: Apache-2.0
"""44 pure bank ANDs, 24 merged point/bank ANDs, eight point helpers.
The cleanup trades an earlier parent release for a conditional cubic phase."""
from dag82 import *

def delayed(e,t,U,V,X,Y):
    # t = (X)(Y + UV). Restore the four forms around both conditional phases.
    # Pivot bits 1,0,2,3 occur exclusively in U,V,X,Y respectively.
    transforms=[]
    for q,f in ((1,U),(0,V),(2,X),(3,Y)):
        assert f&15==1<<q
        transforms+=linear(f^(1<<q),q)
    e.ops+=transforms
    e.measure(t,[(2,3),(2,1,0)])
    e.ops.extend(reversed(transforms))

def mixed(delta,seed=108,early=True):
    e=Emit();b=Banks(e,(len(delta)+15)//16,seed)
    t=tensor(delta);g=factor(t,dense=True);high=[r[0] for r in t]
    assert len(g)>=12
    w,lo=wires(e,ALL[:6])
    point=[w[13]^w[15],w[14]^w[15],w[15]]
    mask=(1<<b.H)-1
    goals=[]
    for i in range(0,12,2):
        r=g[i][0];s=g[i+1][0]
        goals.extend([r[1],r[2],s[8],s[4]^(r[1]&r[2])])
    b.fill(52,goals)
    base=dict(b.live)
    truths={q:[x]*16 for q,x in b.live.items()}
    for m,f in w.items():
        if m:truths[ix(f)]=pure(0,m,mask)
    def val(f):
        return add(*(truths[q] for q in each(f)))
    def subset(seq):return sum(1<<q for q in seq if b.rng.getrandbits(1))
    helpers=[];merges=[];reads=[];hist={}
    for i in range(8):
        u=point[i%3];v=subset(base)
        q=e.scratch(u,v,'point')
        truths[q]=mul(val(u),val(v))
        helpers.append((q,u,v))
    def steer_to(x,i):
        if not b.S.reduce(x)[0]:
            for _ in range(200):
                x2=b.rng.getrandbits(b.H)
                if b.S.reduce(x2)[0]:break
            xgoal=x2
        else:xgoal=x
        pair=b.seek(goal=xgoal,trials=4096)
        assert pair is not None,('no merged product',len(b.live),b.H)
        u,v,z=pair
        u^=point[i%3];v^=point[(i+1)%3]
        q=e.scratch(u,v,'merged')
        merges.append((q,u,v));truths[q]=mul(val(u),val(v))
        assert all(truths[q][j]==z for j in range(13))
        b.live[q]=z;assert b.S.add(z,1<<q)
        return b.S.solve(x)^subset([c[0] for c in helpers])
    for i in range(0,24,4):
        # The last pair needs one extra scratch qubit. Hold back the last
        # merged feature and drain a point helper if possible. Instead, use
        # the last two features for ordinary linear-plane writes below.
        if i==20:break
        u,v,x,y=[steer_to(goals[i+j],i+j) for j in range(4)]
        U=u^w[2];V=v^w[1];X=x^w[4];Y=y^w[8]
        p=mul(val(U),val(V));r=mul(val(X),add(val(Y),p))
        t0=e.scratch(U,V,'cubic_parent')
        e.lin(1<<t0,g[i//2][1])
        if i==0:
            t1=e.scratch(X,Y^(1<<t0),'cubic_child')
            e.lin(1<<t1,g[i//2+1][1])
            if early:
                e.undo(t0,U,V);delayed(e,t1,U,V,X,Y)
            else:
                e.undo(t1,X,Y^(1<<t0));e.undo(t0,U,V)
        else:
            e.gate(X,Y^(1<<t0),g[i//2+1][1]<<11,'cubic_child')
            e.undo(t0,U,V)
        for k,h in enumerate((p,r)):
            commit(*g[i//2+k],h,high)
            rr=rank(h,mask);hist[rr]=hist.get(rr,0)+1
        assert not any(g[i//2][0][j] for j in [1,2])
        assert not any(g[i//2+1][0][j] for j in [4,8])
        reads.extend([U,V,X,Y])
    for i in [20,22]:
        row,out=g[i//2]
        U=steer_to(row[1],i)^w[2];V=steer_to(row[2],i+1)^w[1]
        e.gate(U,V,out<<11,'point_writes')
        h=mul(val(U),val(V));commit(row,out,h,high)
        rr=rank(h,mask);hist[rr]=hist.get(rr,0)+1
        reads.extend([U,V])
    assert len(e.free)==0
    close(e,merges);close(e,helpers);close(e,lo)
    b.live=base;b.refresh()
    tail(b,g,high)
    return e,dict(mixed_rank=len(g),refills=b.misses,point_indices=[13,14,15],
      mixed_ranks=hist,merged_uses=sum((u>>q)&1 for q,_,_ in merges for u in reads),
      helper_uses=sum((u>>q)&1 for q,_,_ in helpers for u in reads),early_parent_release=early)

