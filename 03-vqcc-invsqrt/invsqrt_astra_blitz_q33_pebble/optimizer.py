# SPDX-License-Identifier: Apache-2.0
"""Exact finite register game, in doubled expected Toffolis. No input netlist."""
from collections import defaultdict
from functools import lru_cache
import json
from ortools.sat.python import cp_model as sat
from pysat.solvers import Cadical195
from core import *
import router, mainstage, carry
from functions import toggle,table
carry.activate()

def trial(q,live):
    c=Tape(q)
    c.tag('END')
    c.alloc(live-22)
    return c

def priced(q,head,mask,op):
    kind,j=op
    # Synthetic names are used only for pricing. The public builder allocates
    # actual data wires on its own stack and re-emits every selected gadget.
    n=2+head+3+mask.bit_count()
    if n>q or (kind=='load' and n>=q):return
    live={i for i in range(7) if mask>>i&1}
    if j is not None:live.remove(j)
    names=[f'v{i}' for i in sorted(live,reverse=True)]+[f'b{i}' for i in range(head,16,-1)]
    goals=([f'v{j}'] if j is not None else [])+([] if kind=='park' else [f'b{head+1}'])
    tb=table(tuple(names),tuple(goals))
    if tb is None or len(tb[0])>9:return
    c=trial(q,n+int(kind=='load'))
    w=n if kind=='load' else n-1
    vs=dict(zip(names,range(13,13+len(names))))
    if max(vs.values())>=w:vs=dict(zip(names,range(w-len(names),w)))
    assert min(vs.values())>=10
    toggle(c,w,vs,goals,list(range(min(13,min(vs.values())))),kind!='swap')
    inv=c.mirror(c.ops)
    return int(2*(c.toffolis_exp()+ (0 if kind=='park' else c.toffolis_exp(inv))))

def price_route(q,j,method):
    a=trial(q,25+2+3+j)
    word=list(range(25));small=list(range(30,30+j))
    rest=[25,26];F=[27,28,29]
    flags,close=router.recover(a,F,word,small,rest)
    coef=json.loads((ROOT/'analysis/oriented135.json').read_text())
    if method=='long':router.endpoint.ring(a,flags,word,coef,rest)
    elif a.free:router.masked(a,flags,word,coef,rest,())
    else:router.noaux(a,flags,word,coef,rest)
    close()
    return int(2*a.toffolis_exp())

def price_rows(q,ap,keep,undo):
    a=trial(q,30)
    r,finish=mainstage.divide(a,list(range(20)),list(range(20,27)),ap,keep,undo)
    b=a.rev(a.ops)
    finish()
    assert len(r)==keep+2
    return int(2*(a.toffolis_exp()+a.toffolis_exp(b)))

def plan(q):
    # A vertex identifies the contiguous high digit prefix and the exact
    # subset of live divisor bits. Every edge strictly advances an order.
    start=(0,0);end=(0,1)
    edges=[]
    frontier=set()
    for ap in range(21,q-10):
        for keep in range(20,ap):
            for undo in range(20,keep+1):
                cost=price_rows(q,ap,keep,undo)
                edges.append((start,(keep,127),cost,('bm',ap,keep,undo)))
                frontier.add((keep,127))
    print('BM',q,[(e[-1],e[2]/2) for e in edges],flush=True)
    visited=set()
    while frontier:
        state=min(frontier)
        frontier.remove(state)
        if state in visited:continue
        visited.add(state)
        b,m=state
        live=b+5+m.bit_count()
        if b==25 and m in (1,3,7):
            # Always prefer a clean pulse wire when possible. Width 32
            # uses the flag-code exchange, whose rotation count is fixed.
            if live+2<=q or (q==32 and live+1==q):
                for method in (['short','long'] if live+3<=q else ['short']):
                    cost=price_route(q,m.bit_count(),method)
                    edges.append((state,end,cost,('route',method)))
        swaps=[('swap',i) for i in range(1,7) if m>>i&1] if b<25 else []
        parks=[('park',i) for i in range(1,7) if m>>i&1] if b>=23 else []
        loads=[('load',None)] if b<25 and live<q else []
        for op in loads+swaps+parks:
            kind,i=op
            dest=(b+int(kind!='park'),m^(1<<i if i is not None else 0))
            count=dest[0]+5+dest[1].bit_count()
            if count>q:continue
            val=priced(q,b,m,op)
            if val is None:continue
            edges.append((state,dest,val,op))
            if dest not in visited:frontier.add(dest)
    model=sat.CpModel()
    items=[model.new_bool_var('choice_%d'%i) for i in range(len(edges))]
    for n in sorted(visited|{start,end}):
        left=[x for (a,b,_,_),x in zip(edges,items) if a==n]
        right=[x for (a,b,_,_),x in zip(edges,items) if b==n]
        model.add(sum(left)-sum(right)==int(n==start)-int(n==end))
        model.add_at_most_one(left)
    # Secondary deterministic tie-break. All costs in first objective are
    # integers (one bit of conditional execution per charged repair).
    factor=(len(items)+1)**2
    model.minimize(sum((w*factor+i)*z for i,((_,_,w,_),z) in enumerate(zip(edges,items))))
    so=sat.CpSolver()
    so.parameters.num_search_workers=1
    status=so.solve(model)
    assert status==sat.OPTIMAL and so.objective_value==so.best_objective_bound
    chosen={a:(b,w,op) for (a,b,w,op),z in zip(edges,items) if so.value(z)}
    route=[]
    p=start
    total=0
    while p!=end:
        nxt,price,op=chosen[p]
        total+=price;route.append([p,nxt,op,price/2]);p=nxt
    # Recheck the objective by an independent shortest-path recurrence.
    dist={start:0}
    for st in [start]+sorted(visited,key=lambda s:(s[0],-s[1].bit_count(),s[1])):
        for a,b,w,_ in edges:
            if a==st:dist[b]=min(dist.get(b,10**12),dist[a]+w)
    assert dist[end]==total==int(so.objective_value)//factor
    seq=dict(bm=route[0][2][1:],ops=[r[2] for r in route[1:-1]],method=route[-1][2][-1],estimated_backend=total/2)
    result=dict(width=q,model='ordered high-digit load, exchange and HMR, checked row plans',
                status=so.status_name(status),expected_backend=total/2,lower_bound_in_model=dist[end]/2,
                graph=edges,selected=route,plan=seq)
    (ROOT/f'analysis/plan{q}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(q,len(edges),seq,flush=True)
    return seq

if __name__=='__main__':
    for w in sys.argv[1:] or [35,34,33,32]:plan(int(w))

