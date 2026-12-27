# SPDX-License-Identifier: Apache-2.0
"""Four live exponent wires throughout. Narrow carry and recover routines
adapted from the Council Astra two-clean study attributed in NOTICE."""
from core import *
import residue
from logic import evaluate
from program import CP
def kg(ctrl,t,clean,seq):
    # Khattar-Gidney Fig. 3. x_i is available as a conditional 1
    # after its conjunction has been captured to the left.
    n=len(ctrl)
    if n<=2:
        seq.append(('X' if n==0 else 'CX' if n==1 else 'CCX',*ctrl,t))
        return
    q=[clean]+list(ctrl); free={0}; live=set(range(1,n+1)); ops=[]
    while len(live)>2:
        i=max(h for h in free if sum(a>h for a in live)>=2)
        a,b=sorted(x for x in live if x>i)[:2]
        ops.append(('CCX',q[a],q[b],q[i]))
        if i:ops.append(('X',q[i]))
        live.remove(a);live.remove(b);free.remove(i)
        live.add(i);free.update([a,b])
    seq.extend(ops)
    seq.append(('CCX',*(q[i] for i in sorted(live)),t))
    seq.extend(ops[:0:-1])
    seq.append(('erase',*ops[0][1:]))
def rec4(c,inputs,target):
    # Store d in target while e,f are alive. After mixing e into target,
    # old d can be replayed in the measured-out e slot under its own phase bit.
    assert len(c.free)==4
    xs=inputs[:5]+[inputs[6]]
    rows=residue.carry_pair['gates']
    def term(j,fn):
        g=rows[j];evaluate(c,xs,g['left'],g['right'],fn)
    start=len(c.ops)
    for j in (0,1):
        p=c.alloc()[0];term(j,lambda u,w:c.and_compute(u,w,p));xs.append(p)
    release=c.mirror(c.ops[start:])
    term(2,lambda u,w:c.and_compute(u,w,target));xs.extend((target,None))
    e,f=c.alloc(2);xs.extend([e,f])
    term(4,lambda a,b:c.and_compute(a,b,e))
    term(5,lambda a,b:c.and_compute(a,b,f))
    term(6,lambda a,b:c.ccx(a,b,e))
    c.ccx(inputs[5],e,target)
    m=c.hmr(e)
    term(4,lambda a,b:c.cz(a,b,m))
    xs[8]=e
    term(2,lambda a,b:c.cand_compute(a,b,e,m))
    term(6,lambda a,b:c.cz(a,b,m))
    term(2,lambda a,b:c.cand_erase(a,b,e,m))
    b=c.hmr(f)
    term(4,lambda u,v:c.cand_compute(u,v,e,b))
    term(5,lambda u,v:c.cz(u,v,b))
    term(4,lambda u,v:c.cand_erase(u,v,e,b))
    c.free_([e,f])
    c.xor(target,xs[3],xs[7])
    term(3,lambda u,w:c.ccx(u,w,target))
    c.ops.extend(release);c.free_(xs[6:8])
def narrow_lift(c,src,tgt,cin=None):
    assert len(tgt)==11
    assert len(c.free)==2 and len(set(src[3:]))==1 and cin==None
    start=len(c.ops)
    debt=NW.fwd(c,src,tgt,None)
    a,b,u,h=src[:4];x,y,z=tgt[:3]
    assert set(debt)==set(range(1,10))
    def inv():
        c.flip(tgt)
        t1,tp1=A._maj_compute(c,a,x,None)
        t2,tp2=A._maj_compute(c,b,y,t1)
        c.z(t1,debt[1]);c.z(t2,debt[2])
        A._maj_erase(c,a,x,None,t1,tp1)
        t3,tp3=A._maj_compute(c,u,z,t2)
        # debt[3] will be paid once by the first increment bit's toggle.
        # Drop carry two and repair a cubic phase under its outcome
        b2=c.hmr(t2)
        t=t2
        c.cand_compute(a,x,t,b2)
        c.z(t,b2);c.cx(t,b);c.cx(t,y);c.cz(b,y,b2);c.cx(t,y);c.cx(t,b)
        c.cand_erase(a,x,t,b2);c.free_([t])
        # Conditional +/-1 into high positions since addend is sign extended.
        for w in tgt[3:]:c.cx(h,w)
        c.cx(h,t3)
        helper=c.alloc()[0]
        for j in range(10,2,-1):
            if j in debt:
                c.z(tgt[j],debt[j]);c.z(h,debt[j])
            seq=[];kg([t3]+tgt[3:j],tgt[j],helper,seq)
            for op,*v in seq:
                if op=='erase':c.and_erase(*v,free=False)
                else:getattr(c,op.lower())(*v)
            if j in debt:c.z(tgt[j],debt[j])
        c.free_([helper])
        c.cx(h,t3)
        for w in tgt[3:]:c.cx(h,w)
        m3=c.hmr(t3);c.free_([t3])
        t1,tp1=A._maj_compute(c,a,x,None);t2,tp2=A._maj_compute(c,b,y,t1)
        c.z(t2,m3);c.cx(t2,u);c.cx(t2,z);c.cz(u,z,m3);c.cx(t2,u);c.cx(t2,z)
        A._sum_into(c,u,t2,z)
        A._maj_erase(c,b,y,t1,t2,tp2)
        A._sum_into(c,b,t1,y)
        A._maj_erase(c,a,x,None,t1,tp1)
        A._sum_into(c,a,None,x)
        c.flip(tgt)
    c.install(start,inv)
def update(c,inputs,target,prog,dirties):
    # Compile a polynomial DAG to exact reversible XOR updates. A product
    # whose factors include prior products can always expand to monomials.
    # Split long monomials recursively using a dirty target repaired twice.
    n=len(inputs)
    sched=CP.schedule(prog,n,len(c.free))
    if sched:
        CP.emit(c,prog,inputs,[target],len(c.free),sched=sched)
        return
    # Materialize early products. Above this cut, reduce the polynomial
    # one hidden product at a time by taking its Boolean derivative.
    # B is a dirty line. Updating by B*D before and after toggling B by
    # the hidden product emits exactly product*D, even if D is nonlinear.
    from logic import plain
    scratch=[u for u in dirties if u not in inputs and u!=target]
    wires=list(inputs)
    start=len(c.ops)
    for g in prog['gates'][:len(c.free)]:
        w=c.alloc()[0]
        evaluate(c,wires,g['left'],g['right'],lambda a,b:c.and_compute(a,b,w))
        wires.append(w)
    inv=c.mirror(c.ops[start:])
    live=len(wires)
    cells={i:t for i,t in enumerate(wires)}
    cells.update({100+i:v for i,v in enumerate(scratch)})
    def expr(g):
        result=set()
        for a in g['left']:
            for b in g['right']:result.symmetric_difference_update([tuple(sorted({a,b}-{-1}))])
        return result
    defs={i+n:expr(g) for i,g in enumerate(prog['gates']) if i+n>=live}
    def recurse(poly,out,buf):
        while True:
            hidden=set(j for term in poly for j in term if j in defs)
            if not hidden:
                ids=sorted(set(j for term in poly for j in term))
                ii={j:i for i,j in enumerate(ids)}
                plain(c,out,[cells[j] for j in ids],[tuple(ii[j] for j in term) for term in sorted(poly)])
                return
            j=max(hidden)
            if (j,) in poly:
                poly.symmetric_difference_update({(j,)}|defs[j])
                continue
            terms={t for t in poly if j in t}
            poly-=terms
            q=buf[0]
            toggles={tuple(sorted(q if y==j else y for y in t)) for t in terms}
            for _ in range(2):
                recurse(set(defs[j]),cells[q],buf[1:])
                recurse(set(toggles),out,buf[1:])
    recurse({((j,) if j>=0 else ()) for j in prog['outputs'][0]},target,list(range(100,100+len(scratch))))
    c.ops.extend(inv);c.free_(wires[n:])
