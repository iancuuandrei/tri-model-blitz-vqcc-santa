# SPDX-License-Identifier: Apache-2.0
"""Pack six point functions on a 92-wire register. One clean fan-out wire.
The encoded wires at a point need only span the corresponding bank values.
Re-solve that slice after every update instead of protecting all operands.
"""
from point_search import *
from closure import put_basis
# Real wires for the 92 independent nonconstant components.
ids=[*range(11),*range(46,127)]
def translate(m):
    return sum(1<<ids[j] for j in bits(m))
def affine(Q,v):
    z=solve(Q,v);assert z is not None
    return ((z&1)<<128)^translate(z>>1)

def native_instance(k,offset=0):
    d=json.loads((BASE/f'point{k}.json').read_text())
    W=d['W'];d['gates']=d['G']
    return d,W,span(W),d['P'],d['fan'],d['omitted'],list(range(99))
def materialize(k,record,dest):
    d,W,Q,P,fan,pts,order=native_instance(k,offset=record.get('offset',0))
    gates=d['gates']
    lines=['plan 1','sel 11','words 5 7','scratch 81']
    initial=[ALL,*ADDR]
    for j in order[12:93]:
        x,y=gates[j-12];B=span(initial)
        lines.append(fmt(affine(B,x),affine(B,y),ids[len(initial)-1]))
        initial.append(x&y)
    assert W[:93]==initial
    q=dict(zip(ids,W[1:93]))
    for j in range(35):
        bits0=[str(i) for i in ids if fan[ids.index(i)+1]>>j&1]
        if bits0 or fan[0]>>j&1:
            lines.append(f'l {11+j}'+(' ~' if fan[0]>>j&1 else '')+' = '+' '.join(bits0))
    cur=[0]*92
    pending=fan[93:99].copy()
    def update(b,p,hit,mask):
        # Flip a linear fan-out by one AND on a pivot. Null the pivot
        # coefficient in the two operands by conjugating the other targets.
        j=next(bits(hit));pivot=ids[j]
        targets0=[ids[i] for i in bits(hit^(1<<j))]+[11+i for i in bits(mask)]
        D=[ALL,*q.values()]
        a=solve(span(D),delta(p))
        assert not ((a>>1)&hit).bit_count()%2
        R=[on(x,p) for x in D]
        z=solve(span([(v<<1)^((hit<<1)>>i&1) for i,v in enumerate(R)]),on(b,p)<<1)
        if z is None:raise ValueError(('point projection unavailable',p,len(span(R)),hit.bit_count(),len(span([(v<<1)^((hit<<1)>>i&1) for i,v in enumerate(R)])),len(span(R+[on(b,p)])),len(span([on(v,p) for v in W[:93]]))))
        assert mul(a,D)&mul(z,D)==b
        def conjugate(u):
            return ((u&1)<<128)^translate((u>>1)&~(1<<j))
        cmd=f'c {pivot} > '+' '.join(map(str,targets0))
        if targets0:lines.append(cmd)
        lines.append(fmt(conjugate(a),conjugate(z),pivot))
        if targets0:lines.append(cmd)
        for i in bits(hit):q[ids[i]]^=b
    parity=record['parity']
    if parity:
        pivot=next(bits(parity))
        for i in bits(parity^(1<<pivot)):
            W[93+i]^=W[93+pivot]
            assert pts[i]==pts[pivot]
            pending[pivot]^=pending[i]
    touched=[]
    for stage in record['stages']:
        masks=stage['map']
        if parity:masks=[x^((((x&(parity^(1<<pivot))).bit_count())&1)<<pivot) for x in masks]
        # Each omitted point direction has a first occurrence, where we
        # also supply its contribution to the linear part of the word.
        n=0
        for g in range(6):
            hit=sum(1<<i for i in range(92) if (cur[i]^masks[i])>>g&1)
            if hit:
                update(W[93+g],pts[g],hit,pending[g]);pending[g]=0;n+=1
        cur=masks;touched.append(n)
        assert [q[i] for i in ids]==[w^mul(m,W[93:]) for w,m in zip(W[1:93],cur)]
        B=span([ALL,*q.values()])
        for t in stage['ids']:
            x,y=P[t]
            mask=fan[99+t]<<11
            j=next(bits(mask))
            lines.append(fmt(affine(B,x),affine(B,y),j,mask^(1<<j)))
    assert not any(pending)
    assert all(q[i]==ADDR[i] for i in range(11))
    repair=put_basis(q.copy())
    assert repair
    tail,cx=repair;lines+=tail
    count=sum(l.startswith('s ') for l in lines)
    assert count==81+len(P)+sum(touched) and record['cost']==sum(touched)
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    (dest/f'angle_k_{k}.plan').write_text('\n'.join(lines)+'\n')
    result=dict(k=k,cost=count,switch=touched,products=len(P),batch=list(map(lambda s:len(s['ids']),record['stages'])),basis_cx=cx,trial=record['trial'])
    print(result,flush=True)
    return result
