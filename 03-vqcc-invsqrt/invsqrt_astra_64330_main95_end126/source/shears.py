# SPDX-License-Identifier: Apache-2.0
"""Derive a reversible product substitution in a fixed output polynomial."""
from core import *
from logic import evaluate,plain,factors
from program import program
from itertools import combinations
def mask(g):return sum(1<<j for j in g)
def bitids(n):
    return [i for i in range(n.bit_length()) if n>>i&1]
def derivative(terms,h):
    before=set()
    for row in terms:
        a,b=row
        before=xorprod(before,a,b)
    lower=[t for t in before if h not in t]
    L=[tuple(j for j in t if j!=h) for t in before if h in t]
    return set(lower),L
def xorprod(poly,A,B):
    r=set(poly)
    for i in A:
        for j in B:
            r.symmetric_difference_update([tuple(sorted({i,j}))])
    return r
def choose(p):
    n=len(p['inputs'])
    terms=[(g['left'],g['right']) for g in p['gates']]
    k={'w22':2, 'q18':2,'q19':1,'q20':0}[next(nm for nm in ['w22','q18','q19','q20'] if program(nm)==p)]
    h=n+k
    assert h not in p['outputs'][0]
    assert all(j<=h for aa in terms for ab in aa for j in ab)
    before,L=derivative(terms[k+1:],h)
    for idx in p['outputs'][0]:
        if idx<h:before.symmetric_difference_update([() if idx<0 else (idx,)])
    assert all(n+i in p['outputs'][0] for i in range(k+1,len(terms)))
    v=mask(t[0] for t in L if t)
    phases=sum(not t for t in L)&1
    best=(99,)
    seen=set()
    for d in range(1,1<<h):
        if any((w&d).bit_count()%2 for w in [mask(t) for t in terms[k]]+[v]):continue
        for piv in bitids(d):
            for m in range(1<<h):
                if not (m&d).bit_count()%2:continue
                if m in seen:continue
                seen.add(m)
                q=xorprod(before,bitids(v),bitids(m))
                lin,prod=factors(q)
                cost=k+2+len(prod)+1
                if cost<best[0]:best=cost,d,piv,m,sorted(q),bitids(v),phases
                if cost==len(terms)+1:return best
    return best
def emit(c,wires,target,p):
    score,delta,piv,m,Q,L,phases=choose(p)
    ops=[(g['left'],g['right']) for g in p['gates']]
    k=len(c.free)
    assert k==min(2,len(ops)//2-1)
    w=list(wires);start=len(c.ops)
    for a,b in ops[:k]:
        t=c.alloc()[0]
        evaluate(c,w,a,b,lambda x,y:c.and_compute(x,y,t));w.append(t)
    un=c.mirror(c.ops[start:])
    plain(c,target,w,Q)
    start=len(c.ops)
    # Choose one coordinate of delta as pivot, and change basis so
    # changing that coordinate moves all coordinates of delta.
    indices=bitids(delta^(1<<piv))
    for j in indices:c.cx(w[piv],w[j])
    a,b=ops[k]
    evaluate(c,w,set(a)-{piv},set(b)-{piv},lambda x,y:c.ccx(x,y,w[piv]))
    for j in indices:c.cx(w[piv],w[j])
    undo=c.mirror(c.ops[start:])
    evaluate(c,w,bitids(m),L,lambda x,y:c.ccx(x,y,target))
    if phases:
        for j in bitids(m):c.cx(w[j],target)
    c.ops.extend(undo)
    if phases:
        for j in bitids(m):c.cx(w[j],target)
    c.ops.extend(un)
    c.free_(w[len(wires):])
if __name__=='__main__':
    from verify_logic import run
    for name in ('w22','q18','q19','q20'):
        p=program(name)
        print(name,choose(p),flush=True)
        s=K.Sim(128,36)
        x=np.arange(128,dtype=np.int64)
        s.set_word(range(7),x)
        c=Tape(36);c.alloc(14-min(2,len(p['gates'])//2-1));emit(c,list(range(len(p['inputs']))),7,p)
        s.run(c.ops)
        y=run(p,dict(zip(p['inputs'],[x>>j&1 for j in range(7)])))[0]
        assert np.array_equal(s.q[7],y) and np.array_equal(s.get_word(range(7)),x)
        assert not s.q[8:].any() and not s.sign.any()
        print('count',c.toffolis_exp(),'diff',np.sum(s.q[7]!=y))

