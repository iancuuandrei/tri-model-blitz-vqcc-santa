# SPDX-License-Identifier: Apache-2.0
"""Partial Boolean functions with cofactor completion, in-place XOR and borrowed MCX."""
import itertools, json
from functools import lru_cache
from core import *
from logic import plain, factors
from prefix import solve
from states import samples
from program import via, program, CP

def mcx(c,controls,target,dirty=()):
    n=len(controls)
    assert len(set(controls+[target]))==n+1
    if n==0:c.x(target)
    elif n==1:c.cx(controls[0],target)
    elif n==2:c.ccx(*controls,target)
    elif c.free:
        a,b,*tail=controls
        t=c.and_compute(a,b)
        mcx(c,[t]+tail,target,dirty)
        c.and_erase(a,b,t)
    else:
        d=[i for i in dict.fromkeys(dirty) if i not in controls and i!=target]
        assert len(d)>=n-2,(controls,target,d)
        for _ in range(2):
            for i in range(n-1,1,-1):c.ccx(controls[i],d[i-2],target if i==n-1 else d[i-1])
            c.ccx(controls[0],controls[1],d[0])
            for i in range(2,n-1):c.ccx(controls[i],d[i-2],d[i-1])

def triangular(c,w,x,terms,dirty):
    """Factor nonlinear terms by a common quadratic product. Borrowed
    controls are toggled and restored twice to remove their original values."""
    plain(c,w,x,[a for a in terms if len(a)<=2])
    many={tuple(a) for a in terms if len(a)>2}
    while many:
        mask={}
        for m in sorted(many):
            for p in itertools.combinations(m,2):mask.setdefault(p,[]).append(m)
        a,b=max(mask,key=lambda k:len(mask[k]))
        group=mask[a,b]
        many.difference_update(group)
        if len(group)==1:
            mcx(c,[x[i] for i in group[0]],w,dirty)
            continue
        y,z=x[a],x[b]
        if c.free:
            t=c.and_compute(y,z)
            aux=dirty
        else:
            t,*aux=dirty
        inner=[tuple(i for i in q if i not in (a,b))+(len(x),) for q in group]
        if t in dirty:
            for _ in range(2):
                c.ccx(y,z,t)
                triangular(c,w,x+[t],inner,aux+[y,z])
        else:
            triangular(c,w,x+[t],inner,list(aux)+[y,z])
            c.and_erase(y,z,t)

@lru_cache(None)
def terms(tab):
    n=len(tab).bit_length()-1
    ids=[i for i,x in enumerate(tab) if x>=0]
    target=sum(tab[k]<<i for i,k in enumerate(ids))
    one=(1<<len(ids))-1
    columns=[sum(((k>>j)&1)<<i for i,k in enumerate(ids)) for j in range(n)]
    # Include both polarities of all products of three or more controls.
    # Work in packed GF(2) so don't-care completions never require a floating solve.
    best=None
    rng=np.random.default_rng(20261226)
    basis=[v for j in range(n+1) for v in itertools.combinations(range(n),j)]
    for p in ([0,(1<<n)-1]+[int(x) for x in rng.integers(0,1<<n,min(12,1<<(n-1)))]):
        X=[x^(one if p>>i&1 else 0) for i,x in enumerate(columns)]
        vals={():one}
        for v in basis[1:]:vals[v]=vals[v[:-1]]&X[v[-1]]
        a=solve([vals[v] for v in basis],target)
        assert a is not None
        tt=tuple(v for i,v in enumerate(basis) if a>>i&1)
        cost=len(factors([v for v in tt if len(v)<3])[1])+sum(4*(len(t)-2) for t in tt if len(t)>2)
        cand=cost,p,tt
        if best is None or cand<best:best=cand
        if cost<3:break
    return best[1:]

def fill(c,w,x,tab,dirty):
    first=len(c.ops)
    p,tt=terms(tab)
    inv=[a for i,a in enumerate(x) if (p>>i)&1]
    c.flip(inv)
    triangular(c,w,list(x),tt,[d for d in dirty if d not in x and d!=w])
    c.flip(inv)
    price=c.toffolis_exp(c.ops[first:])
    if price>8 and len(x)<=9:
        from basis import fit,emit
        options=[fit(tuple(tab),k,3 if len(x)<8 else 1) for k in range(min(2,len(c.free))+1)]
        plans=[p for p in options if p and p[0]<price]
        if plans:
            plan=min(plans,key=lambda t:t[0])
            del c.ops[first:]
            emit(c,w,list(x),plan)
            assert c.toffolis_exp(c.ops[first:])==plan[0]

@lru_cache(None)
def table(names,goals):
    tab=samples(names,goals)
    if tab is None:return
    # Greedy support minimization by exact projection of the care rows.
    use=list(names)
    for i in reversed(range(len(names))):
        if len(use)==1:break
        q=len(tab)//2
        a=np.array(tab,dtype=np.int8).reshape(-1,2,1<<i)
        if (a[:,0]*a[:,1]==0).any() and np.any((a[:,0]>=0)&(a[:,1]>=0)&(a[:,0]!=a[:,1])): continue
        use.pop(i)
        tab=tuple(map(int,a.max(axis=1).ravel()))
    return tuple(use),tab

def toggle(c,w,vars,goals,dirty,zero=False):
    """Try a cached XAG when a compatible temporary layout exists."""
    if len(goals)==1:
        g=goals[0]
        if g in ('b22','b23','b24','b25','v3','v4','v5','v6'):
            prog=program(('w'+g[1:]) if g[0]=='b' and g!='b25' else 'q'+str(15+(int(g[1:]) if g!='b25' else 6)))
            if g=='b25':prog=dict(prog,inputs=['q20','w24','q21'])
            names=['v'+str(int(t[1:])-15) if t[0]=='q' else 'b'+t[1:] for t in prog['inputs']]
            if all(n in vars for n in names):
                ins=[vars[n] for n in names]
                sched=(CP.schedule_acc if zero else CP.schedule)(prog,len(ins),len(c.free))
                if sched:
                    (CP.emit_acc if zero else CP.emit)(c,prog,ins,[w],len(c.free),sched=sched)
                    return
                if g in ('b24','b25','v5','v6') or (g=='b23' and c.free):
                    return via(c,ins,w,prog,dirty,zero)
    ret=table(tuple(vars),tuple(goals))
    assert ret is not None,(tuple(vars),goals)
    names,tab=ret
    key=','.join(goals)+'|' + ','.join(names)
    if key in exact:
        prog=exact[key]
        ins=[vars[n] for n in names]
        sched=(CP.schedule_acc if zero else CP.schedule)(prog,len(ins),len(c.free))
        if sched:
            (CP.emit_acc if zero else CP.emit)(c,prog,ins,[w],len(c.free),sched=sched)
            return
        if len(prog['gates'])<=2:
            return via(c,ins,w,prog,dirty,zero)
    fill(c,w,[vars[n] for n in names],tab,dirty)

path=ROOT/'analysis'/'synth.json'
exact=json.loads(path.read_text()) if path.exists() else {}
if __name__=='__main__':
    from vendor.invsqrt_fk_minand_sb import solve_cegar
    out={}
    for width in (24,23):
        for t in range(16,width-11,-1):
            goals=(f's{t}',)+((f's{t+1}',) if t<16 else ())
            keys=tuple(f'v{j}' for j in range(6,-1,-1))+(f'r{t}_{width}',)
            names,tab=table(keys,goals)
            if len(names)>5:continue
            patt={tuple(i>>j&1 for j in range(len(names))):(v,) for i,v in enumerate(tab) if v>=0}
            key=','.join(goals)+'|'+','.join(names)
            for k in range(1,5):
                p,_=solve_cegar(patt,len(names),1,k,'cadical195')
                print(key,k,p is not None,flush=True)
                if p:out[key]=p;break
    path.write_text(json.dumps(out,indent=2)+'\n')
