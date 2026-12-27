# SPDX-License-Identifier: Apache-2.0
"""Pack six point functions on a 92-wire register. One clean fan-out wire.
The encoded wires at a point need only span the corresponding bank values.
Re-solve that slice after every update instead of protecting all operands.
"""
from geometry import *
from window import fmt
from omission import put_basis
# Real wires for the 92 independent nonconstant components.
ids=[*range(11),*range(46,127)]
def translate(m):
    return sum(1<<ids[j] for j in bits(m))
def affine(Q,v):
    z=solve(Q,v);assert z is not None
    return ((z&1)<<128)^translate(z>>1)
def native_instance(k,save=False,offset=0):
    d=json.load(open(f'data{k}.json'));V=d['V']
    # Directly retain one direction at each of the smaller special points.
    ps=d['points']; distinct=sorted(set(ps))
    choices=[]
    for p in distinct[:2]:
        ii=[91+j for j,x in enumerate(ps) if x==p]
        choices.append(ii[offset%len(ii)]);offset//=len(ii)
    extra=[j for j in range(91,99) if j not in choices]
    order=[*range(91),*choices,*extra]
    W=[V[j] for j in order]
    Q=span(W);P=d['pairs']
    targets35=targets(np.load('inherited/guarded.npz')['angle_words'],k)
    S=span([*W,*[x&y for x,y in P]])
    coeff=[solve(S,x) for x in targets35];assert None not in coeff
    fan=[sum(((x>>i)&1)<<j for j,x in enumerate(coeff)) for i in range(len(S))]
    assert len(S)==99+len(P) and all(fan[99:])
    pts=[key_point(v) for v in W[93:]]
    eq=[(solve(Q,u)>>1,solve(Q,v)>>1) for u,v in P]
    mask=[solve(Q,delta(p))>>1 for p in sorted(set(pts))]
    if save:
        def fmt128(v):return f'{v&((1<<64)-1)} {v>>64}'
        dump=[f'{len(P)} {len(mask)}', ' '.join(map(str,pts)),*(fmt128(x) for x in mask)]
        dump += [fmt128(x)+' '+fmt128(y) for x,y in eq]
        dump += [hex(w)[2:] for w in W[1:]]
        Path(f'input{k}.{save}.txt').write_text('\n'.join(dump)+'\n')
    return d,W,Q,P,fan,pts,order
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
if __name__=='__main__':
    if sys.argv[1]=='dump':
        for k in CODED:
            for i in range(2 if k not in [9,10,13,14] else 4):native_instance(k,save=str(i),offset=i)
    if sys.argv[1]=='emit':
        stats=[]
        for k in map(int,sys.argv[3:]):
            record=json.load(open(f'choice{k}.json'))
            stats.append(materialize(k,record,sys.argv[2]))
        (Path(sys.argv[2])/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
