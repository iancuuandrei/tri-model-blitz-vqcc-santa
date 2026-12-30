# SPDX-License-Identifier: Apache-2.0
"""Bounded-window ANF compiler. Low spills are included in output corrections."""
from solver145 import *

def cmul(live,goal,rng):
    # Represent a quotient as a sum of products with fixed first operands.
    # This total fallback uses the quadratic closure and one destination.
    keys=[q for q in live if q!=128]
    for trial in range(3):
        q=d._span(live.values())
        terms=[]
        for i in range(10+len(keys)):
            a=dot(int.from_bytes(rng.bytes(16),'little')&((1<<len(keys))-1),[1<<v for v in keys]) if i<10 else 1<<keys[i-10]
            x=dot(a,live)
            for k in keys:
                if d._add(q,x&live[k],1<<len(terms)) is None:terms.append((a,1<<k))
            ans=d._solve(q,goal)
            if ans is not None:
                ab={}
                for j in each(ans):
                    u,v=terms[j]
                    ab[u]=ab.get(u,0)^v
                return [(a,b) for a,b in ab.items()]
    raise ValueError('incomplete quadratic closure')

def compile145(x,y,b=3,seed=145,stages=None,slack=8):
    tic=time.time()
    A,J=x.shape
    H,hi,low,car,ps,logs,active=problem(x,y,b,seed,stages)
    e=Emit()
    start=11+7*J
    e.free=set(range(start,128))
    brackets=[('CX',16+7*j,17+7*j) for j in range(J)]
    e.ops+=brackets
    wires={1<<i:1<<i for i in range(b)}
    stack=[]
    for mask in active:
        if mask in wires:continue
        for a in list(wires):
            if a&mask==a and a^mask in wires:
                u,v=wires[a],wires[mask^a]
                q=e.scratch(u,v,'low')
                stack.append((q,u,v))
                wires[mask]=1<<q
                break
        else:raise ValueError(('missing low basis',mask))
    for k in active:e.lin(wires[k],low[k])
    base={128:(1<<H)-1,**{b+i:pack((np.arange(H)>>i)&1) for i in range(11-b)},**car}
    live=base.copy()
    pure=Lin()
    births=[]
    def record(w):
        if pure.add(live[w],1<<len(births)):births.append((len(e.ops),w))
    for w in live:record(w)
    assert len(base)==len(pure)
    rng=np.random.default_rng(seed)
    cap=len(live)+len(e.free)
    moves=0
    anchors=[]
    # Project future needs into the quotient by protected wires. Keeping
    # their earliest independent overlaps minimizes premature recomputation.
    def release(goals):
        nonlocal moves
        S=d._span([*base.values(),*anchors])
        piv=None
        for z in goals:
            if len(S)>=H-1:break
            d._add(S,z)
        for t,z in live.items():
            val=d._add(S,z,1<<t)
            if val is None:
                if piv is None:piv=t
            elif piv is not None and val>>piv&1:
                live[t]^=live[piv]
                e.ops.append(('CX',piv,t))
        if piv is None:
            # One live direction must be discarded even if all are needed.
            # The first dependent suffix is dispensable, never the prefix.
            if not goals:raise ArithmeticError('no release')
            # The highest used independent goal is precisely the last
            # prefix pivot needed for containment. Jump over redundant
            # suffixes, retaining the same oldest-first release decision.
            basis=d._span([*base.values(),*anchors])
            for index,value in enumerate(goals):
                if len(basis)>=H-1:break
                d._add(basis,value,1<<index)
            last=max(d._solve(basis,value).bit_length() for value in live.values())-1
            assert 0<=last<len(goals)
            return release(goals[:last])
        assert start<=piv<128
        ev=d._measure_single_quad(live,piv,H)
        assert ev
        e.measure(piv,[tuple(i for i in term if i!=128) for term in ev[2]])
        moves+=1

    def addprod(uv,tag='high'):
        q=e.alloc()
        z=0
        for u,v in uv:
            e.gate(u,v,1<<q,tag)
            z^=dot(u,live)&dot(v,live)
        live[q]=z
        record(q)
        return z

    def random_product():
        keys=[q for q in live if q!=128]
        for it in range(500):
            a,c=rng.choice(len(keys),2,replace=False)
            u,v=keys[int(a)],keys[int(c)]
            if pure.reduce(live[u]&live[v])[0]:
                return addprod([(1<<u,1<<v)])
        raise ArithmeticError('missing pure')
    def targetlist():
        return [v for p in ps for v in p[3:]]
    def fire():
        S=d._lookup(live)
        left=[]
        for item in ps:
            o,ma,mb,r,s=item
            u=d._solve(S,r)
            if u is None or (v:=d._solve(S,s)) is None:
                left.append(item)
                continue
            e.gate(u^dot(mb,wires),v^dot(ma,wires),o<<11,'writes')
        ps[:]=left

    two=0
    multi=0
    block=[]

    while ps:
        if moves>1800:raise ValueError('window stalled')
        goals=targetlist()
        if not block:
            block=ps[:(cap-len(base)-1)//2]
        # Lock only the earliest remaining prefix that fits after a release.
        if not e.free:
            release(goals[:H])
        dim=len(live)
        gap=H+2-2*dim
        focus=max(1,gap-slack)
        # When the window is too narrow to build a single-product prefix,
        # accumulate several products directly into the same clean qubit.
        Q=d._span(live.values())
        todo=[]
        for z in (z for pair in block for z in pair[3:]):
            if d._add(Q,z) is None:todo.append(z)
        if dim<cap-1 and len(todo)<focus:
            for z in goals[2*len(block):]:
                if d._add(Q,z) is None:todo.append(z)
                if len(todo)>=focus:break
        assert todo

        found=None
        if len(todo)>=focus:
            found=d._steer_cut_call(H,live,todo if b==4 or (dim==cap-1 and focus>1) else todo[:focus],rng,1<<min(14,max(6,slack+3)),1)
            if found is None:
                found=d._steer_cut_call(H,live,todo,rng,1024,1)
        if found is not None:
            assert addprod([found[:2]])==found[2]
        elif dim<cap-1 and dim<23:
            random_product()
        else:
            p=d._coset_2and_call(H,live,todo[:1],rng,max_tries=12)
            if p is not None:
                assert addprod([p[:2],p[2:4]])==p[4]
                two+=1
            else:
                addprod(cmul(live,todo[0],rng))
                multi+=1
        fire()
        block=[p for p in block if p in ps]

    for item in reversed(stack):e.undo(*item)
    while any(pure.reduce(z)[0] for z in hi):
        if not e.free:release([])
        random_product()
    added=0
    while (events:=d.combo_hmr_schedule(base,live,H)) is None:
        if not e.free:release([])
        S=d._span(live.values())
        keys=[1<<t for t in base if t!=128]+[1<<w for w,z in live.items() if z in anchors]
        for attempt in range(512):
            j,k=[dot(int(rng.integers(1,1<<len(keys))),keys) for _ in range(2)]
            z=dot(j,live)&dot(k,live)
            if d._solve(S,z) is None:
                assert addprod([(j,k)],'bridge')==z
                anchors.append(z)
                added+=1
                break
        else:raise ArithmeticError('no terminal')
    for ev in events:
        if ev[0]=='C':e.ops.append(('CX',ev[1],ev[2]))
        else:e.measure(ev[1],[tuple(q for q in term if q!=128) for term in ev[2]])
    assert e.free==set(range(start,128))
    inject={}
    for i,z in enumerate(hi):
        for j in each(pure.solve(z)):inject[j]=inject.get(j,0)^(1<<i)
    for j in sorted(inject,reverse=True):
        pos,q=births[j]
        e.ops[pos:pos]=broadcast(1<<q,inject[j])
    e.ops+=brackets[::-1]
    raw=serialize_ops(e.ops,j=J)
    return raw,dict(b=b,H=H,J=J,cap=cap,carriers=len(car),stages=logs,
            components=e.stats,evictions=moves,two_product=two,multi_product=multi,
            seed=seed,slack=slack,seconds=round(time.time()-tic,4),peak_bytes=peak())






