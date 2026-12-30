# SPDX-License-Identifier: Apache-2.0
"""m16 dense conditional trajectory price. 7+3+5 low coordinates, 3+3+5 products."""
from audit120 import *
from native import Emit,each,dot,linear,pack
import engines as eg, follow112 as f, compile_table as d
import random

def compile_dense(x,y,seed=120):
    assert x.shape==y.shape==(1473,5)
    delta=x^y
    assert not np.any(((delta>>6)^(delta>>5))&1)
    delta&=63
    par=((x>>5)^(x>>6))&1
    assert np.array_equal(par,par[::16][np.arange(len(x))//16])
    X,fan,hi,lo,sp=f.model(delta)
    assert len(fan)==16 and not sp
    # All four linear coordinates in the first block, leaving 3 and 5
    # entirely nonlinear coordinates for the later blocks.
    groups=[[1,2,4,8,3,7,11],[5,9,13],[6,10,12,14,15]]
    plans=f.packed_plan(X[:-1],fan,groups,seed)
    flat=sum(plans,[])
    lo=f.low_correction(lo,flat)
    base=eg.basehi(93,4)
    base.update({17+j*7:pack(par[::16,j]) for j in range(5)})
    terminal=d.solve_terminal_hyperplane(vec(delta),list(base.values()),flat,92,4)
    assert terminal is not None
    mask=(1<<92)-1
    def lift(x):return (x&mask)|(((x&terminal).bit_count()&1)<<92)
    assert all(lift(x)==x for x in base.values())
    live=base.copy()
    rng=random.Random(seed)
    e=Emit()
    bracket=[('CX',16+7*j,17+7*j) for j in range(5)]
    e.ops+=bracket
    while len(live)<92:
        span=d._lookup(live)
        keys=[q for q in live if q!=128]
        for _ in range(500):
            u,v=[sum(1<<q for q in keys if rng.getrandbits(1)) for _ in range(2)]
            z=dot(u,live)&dot(v,live)
            if lift(z)==z and d._solve(span,z) is None:break
        else:raise ValueError('terminal decoder')
        q=e.scratch(u,v,'high')
        live[q]=z
    for s,a,b,F,G in flat:eg.w.accumulate(hi,lift(F)&lift(G),s)
    basis=d._lookup(live)
    for i,xh in enumerate(hi):
        e.ops+=linear(d._solve(basis,xh),11+i)
    def measure(ev):
        if ev[0]=='C':e.ops.append(('CX',*ev[1:]))
        else:e.measure(ev[1],[tuple(i for i in t if i!=128) for t in ev[2]])
    for g,plan in zip(groups,plans):
        wires={1:1,2:2,4:4,8:8}
        stack=[]
        pending=plan.copy()
        for m in g:
            if m.bit_count()>1:
                if not e.free:
                    need=[lift(v) for z in pending for v in z[3:]]
                    assert len(d._span(list(base.values())+need))<len(live)
                    phi=d._choose_release_phi(list(live.values()),need,list(base.values()),93)
                    hit=[q for q,v in live.items() if (v&phi).bit_count()&1]
                    t=hit[0]
                    assert t>=46
                    for i in hit[1:]:
                        e.ops.append(('CX',t,i))
                        live[i]^=live[t]
                    measure(d._measure_single_quad(live,t,93))
                u,v=next((x0,wires[m^j]) for j,x0 in wires.items() if j&m==j and m^j in wires)
                t=e.scratch(u,v,'low')
                stack.append((t,u,v))
                wires[m]=1<<t
            e.lin(wires[m],lo[m])
            basis=d._lookup(live)
            ready=sum(1<<j for j in wires)
            for pair in pending.copy():
                s,a,b,F,G=pair
                if (a|b)&~ready:continue
                u,v=[d._solve(basis,lift(q)) for q in (F,G)]
                e.gate(u^dot(b,wires),v^dot(a,wires),s<<11,'writes')
                pending.remove(pair)
        assert not pending
        eg.w.close(e,stack)
    for ev in d.combo_hmr_schedule(base,live,93):measure(ev)
    e.ops+=bracket
    assert len(e.free)==82
    return kc.encode_kmb(e.ops),dict(components=e.stats,groups=groups,planes=list(map(len,plans)),T=terminal,compiler_seed=seed)

if __name__=='__main__':
    with np.load('champion/dense16.npz') as z:x,y=z['prev'],z['next']
    raw,row=compile_dense(x,y)
    print(row,flush=True)
    save('champion/dense16_carrier.kmb',raw,x,y,'trajectory',12044,**row)
