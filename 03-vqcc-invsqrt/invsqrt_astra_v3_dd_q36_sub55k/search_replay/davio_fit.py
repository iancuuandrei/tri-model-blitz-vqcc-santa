"""Limited-space decision tree compiler for multiplicative and affine leaves."""
import random
from functools import lru_cache
from davio import affine
def eval_node(tree,x,n):
    if tree[0]=='leaf':
        y=0
        for i,v in tree[1].items():
            if i==n or (x>>i)&1:y^=v
        return y
    if tree[0]=='xor':
        _,j,b,ca,cb=tree
        y=eval_node(ca,x,n)
        if b^((x>>j)&1):y^=eval_node(cb,x,n)
        return y
    return eval_node(tree[1+((x>>tree[0])&1)],x,n)
def cost_f(f,n,p):
    if not p:return (0,len(f))
    ctr={}
    for i,mask in f.items():ctr.setdefault(mask,0);ctr[mask]|=int(i!=n)
    def mc(t):return 0 if t<=1 else 1 if t==2 else 4*(t-2)
    return sum(mc(p+need) for need in ctr.values()),2*len(f)+2*len(ctr)
def solve(x,y,n,clean):
    data=tuple(sorted(zip(map(int,x),map(int,y))))
    order=list(range(n));rng=random.Random(231)
    best=None
    for it in range(13):
        if it==1:order.reverse()
        elif it>=2:rng.shuffle(order)
        @lru_cache(maxsize=16384)
        def rec(rows,idx,p,c):
            f=affine(rows,n)
            if f is not None:return (*cost_f(f,n,p),('leaf',f))
            j=order[idx];b=1<<j
            t0={a:r for a,r in rows if not a&b}
            t1={a^b:r for a,r in rows if a&b}
            if not t0 or not t1:return rec(tuple((t0 or t1).items()),idx+1,p,c)
            common=tuple(sorted((a,t0[a]^t1[a]) for a in t0.keys()&t1.keys()))
            if not any(r for a,r in common):
                return rec(tuple(sorted((t0|t1).items())),idx+1,p,c)
            charge=int(p==1 and c>0)
            pp=1 if charge else p+1
            q=c-charge
            opts=[]
            # Synthesize a difference on the intersection, then correct the base on
            # every selected-only address using that actual extension.
            ad,bd,td=rec(common,idx+1,pp,q)
            directions=[0,1] if n-idx<=4 else [it&1]
            for inv in directions:
                positive=t0 if inv else t1
                base=dict(t1 if inv else t0)
                for a in positive.keys()-base.keys():base[a]=positive[a]^eval_node(td,a,n)
                aa,ba,ta=rec(tuple(sorted(base.items())),idx+1,p,c)
                opts.append((aa+ad+charge,ba+bd+charge*3,('xor',j,inv,ta,td)))
            if n-idx<=5 or it<2:
                aa,ba,ta=rec(tuple(sorted(t0.items())),idx+1,pp,q)
                ab,bb,tb=rec(tuple(sorted(t1.items())),idx+1,pp,q)
                opts.append((aa+ab+charge,ba+bb+charge*5,(j,ta,tb)))
            return min(opts,key=lambda z:z[:2])
        sol=rec(data,0,0,clean)
        rec.cache_clear()
        if best is None or sol[:2]<best[:2]:best=sol
    assert all(eval_node(best[2],a,n)==r for a,r in data)
    return best[2]
