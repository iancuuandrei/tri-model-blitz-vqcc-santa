# SPDX-License-Identifier: Apache-2.0
"""Realize a mixed 3+8 cache. Only disposable scratch is ever a nonlinear control."""
from support38 import *
from emit import emit,prove
from archive import dump
from kmb import Circuit
def realize(folder):
    root=Path(folder);rec=json.loads((root/'keeper.json').read_text())
    k=rec['k'];goal=rec['goal'];terms=rec['terms'];order=iter(rec['trajectory'])
    w=np.load(root/'factor.npz')['angle_words']
    delta=w[:,k*5:k*5+5]^w[:,k*5-5:5*k]
    residual=wordcols(delta)
    def high(x):return sum(255<<(j*8)for j in bits(x))&ALL
    def lowfn(x):return x*sum(1<<(j*8)for j in range(153))&ALL
    q=qbase.copy();bias={i:0 for i in range(46,50)}
    first=['plan 1','sel 11','words 5 7','scratch 81','s 46 = 0 * 1','s 47 = 0 * 2','s 48 = 1 * 2','s 49 = 46 * 2']
    events=[];atoms={};rng=Random(3119*k+172)
    # Independent high products can supply linear corrections while live.
    source={}
    for i,x in q.items():add(source,high(x),1<<i)
    for i,x in low.items():add(source,lowfn(x),1<<i)
    def create(a,b,prod):
        t=next(i for i in range(50,127)if i not in q)
        assert linear_lookup(q,prod) is None
        add(source,high(prod),1<<(129+len(events)));atoms[len(events)]=t
        events.append(fmt(a,b,t));q[t]=prod
    for a,b in rec['ev']:create(linear_lookup(q,a),linear_lookup(q,b),a&b)
    def shifted(h,y):
        for i in bits(y):
            if i>=46:h^=bias[i]
        return h
    def release(phi):
        hits=[i for i,x in q.items() if (x&phi).bit_count()&1]
        assert hits and min(hits)>=50
        t=hits[0];affected=hits[1:]
        for j in hits[1:]:q[j]^=q[t]
        for j in bias:
            if ((bias[j]|1<<(153+j-46))&phi).bit_count()%2:
                affected.append(j);bias[j]^=q[t]
        if affected:events.append(f'c {t} > '+' '.join(map(str,affected)))
        events.append(measure(q,t))
    def request(h,y):
        r=shifted(h,y)
        if linear_lookup(q,r) is not None:return
        phi=next(order)
        if phi:release(phi)
        r=shifted(h,y);a,b,v=new_and(q,r,rng);create(a,b,v)
        assert linear_lookup(q,r) is not None
    for ix,(y,z,h,g,c) in enumerate(terms):
        u=solve(Lspan,y);v=solve(Lspan,z)
        request(h,u);request(g,v)
        a=linear_lookup(q,shifted(h,u))^u;b=linear_lookup(q,shifted(g,v))^v
        fan=[]
        for bit in bits(c):
            j=7*(bit//6)+bit%6
            fan.append(j)
            if bit%6==5:fan.append(j+1)
        prod=(high(h)^lowfn(y))&(high(g)^lowfn(z))
        for j in fan:residual[j]^=prod
        events.append(fmt(a,b,11+fan[0],sum(1<<(11+i)for i in fan[1:])))
    for a in rec['anchors']:request(a,0)
    assert next(order,None)==None and len(atoms)==rec['high']
    # Drop the mixed low coordinates while their offsets still admit
    # a quadratic phase expansion over the surviving high wires.
    a=linear_lookup(q,bias[46]);assert a is not None
    if a:events.append('l 46 = '+' '.join(map(str,bits(a))))
    bias[46]=0
    for j,key in ((49,'46.2'),(48,'1.2'),(47,'0.2'),(46,'0.1')):
        Q=q.copy();Q[j]=bias[j]
        events.append(measure(Q,j)+' '+key)
    fixes=[];assert install(q,fixes,rec['anchors'])==77
    events.extend(x[0]for x in fixes)
    corrections={}
    for j,x in enumerate(residual):
        m=solve(source,x);assert m is not None
        if m&((1<<129)-1):
            first.append(f'l {11+j} '+('~ 'if m>>128&1 else '')+'= '+' '.join(str(i)for i in bits(m&((1<<128)-1))))
        for i in bits(m>>129):corrections.setdefault(i,[]).append(11+j)
    lines=first.copy()
    for i,op in enumerate(events):
        lines.append(op)
        if i in corrections:lines.append(f'c {atoms[i]} > '+' '.join(map(str,corrections[i])))
    plan=root/'coupled.plan';plan.write_text('\n'.join(lines)+'\n')
    obj=plan.with_suffix('.kmb');obj.write_bytes(emit(plan))
    proof=prove(Circuit.from_file(obj),delta)
    assert proof['ccx']==rec['cost']
    dump(root/'coupled.proof.json',proof);print('full XOR',k,proof,flush=True)
if __name__=='__main__':realize(sys.argv[1])