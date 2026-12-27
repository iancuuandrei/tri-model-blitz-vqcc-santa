# SPDX-License-Identifier: Apache-2.0
"""Gate lowering. All wire allocation, measurement scheduling and textual output use the ThemBones kit."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
import invsqrt_fc_arith as A
import root
import numpy as np
ONE=A.ONE

def circuit(m,cap=None):
    c=K.Circ(22)
    c.cap=cap or 29+m
    c.narrow=True
    c.cuccaro_fwd=True
    c.blocks={}
    c.logs=[]
    return c

def inplace(c,src,tgt,cin):
    """Cuccaro on the data wires. XOR the final MAJ directly, even with no clean top source."""
    n=len(tgt)
    i0=NW._cuccaro_alias(src,n,cin)
    a=tgt[0] if i0 else cin
    chain=[]
    for i in range(int(i0),n-2):
        b,z=tgt[i],src[i]
        assert isinstance(z,int) and isinstance(a,int)
        c.cx(z,b); c.cx(z,a); c.ccx(a,b,z)
        chain.append((a,b,z))
        a=z
    b,z=tgt[-2],src[-2]
    assert isinstance(a,int)
    t=tgt[-1]
    if z in (ONE,None):
        c.ccx(a,b,t)
        if z==ONE:c.cx(a,t);c.cx(b,t);c.x(b)
    else:
        c.cx(a,z);c.cx(a,b);c.ccx(z,b,t);c.cx(a,t);c.cx(a,b);c.cx(a,z);c.cx(z,b)
    NW._xor_src(c,src[-1],t)
    c.cx(a,b)
    for a,b,z in reversed(chain):
        c.ccx(a,b,z);c.cx(z,a);c.cx(a,b)
    if i0:c.x(tgt[0])

def add(c,src,tgt,cin=None):
    """Use the exact available bank, including unconsumed dividend positions."""
    n=len(tgt)
    if n==0:return
    src=(list(src)+[None]*n)[:n]
    if n==1:
        NW._xor_src(c,src[0],tgt[0])
        NW._xor_src(c,cin,tgt[0])
        return
    free=c.cap-c.live
    prefix=NW.free_prefix(src,n,cin)
    L=n-2-prefix
    if L<=free and (L==0 or free>=1):
        # The top carry XORs directly into the last sum wire.
        if L==0:
            NW.fwd(c,src,tgt,cin)
        else:
            NW.game_add(c,src,tgt,cin,{},free)
        kind='bank'
    elif free>=2 and NW.feasible(src,tgt,cin,free):
        NW.block(c,src,tgt,cin)
        kind='pebble'
    elif NW.cuccaro_need(src,tgt,cin)<=free:
        NW.hybrid_add(c,src,tgt,cin,{},free)
        kind='borrow'
    elif NW.cuccaro_need(src,tgt,cin)==1 and (src[-2] in (ONE,None)) and (isinstance(cin,int) or NW._cuccaro_alias(src,n,cin)):
        inplace(c,src,tgt,cin)
        kind='borrow_all'
    else:
        raise ValueError(('insufficient carry bank',c.tags[-1],n,free,src,tgt,cin))
    c.logs.append((c.tags[-1][1],n,free,L,kind))
    assert c.peak<=c.cap,(c.peak,c.cap,c.tags[-1])

def frame(c,s,tgt):
    if s==ONE:return
    for w in tgt:
        c.x(w)
        if s is not None:c.cx(s,w)

def fadd(c,s,src,tgt,cin=None):
    frame(c,s,tgt)
    add(c,src,tgt,cin)
    frame(c,s,tgt)

def mcx(c,controls,target,dirty=()):
    controls=list(controls)
    n=len(controls)
    if n==0:return c.x(target)
    if n==1:return c.cx(controls[0],target)
    if n==2:return c.ccx(*controls,target)
    if c.live<c.cap:
        a,b=controls[:2]
        t=c.and_compute(a,b)
        mcx(c,[t]+controls[2:],target,list(dirty)+[a,b])
        c.and_erase(a,b,t)
    else:
        assert dirty
        t=dirty[0]
        if len(dirty)>=n-2:
            # Barenco dirty chain. Invert all toggles on the auxiliaries in both sweeps.
            for _ in range(2):
                for i in range(n-1,1,-1):
                    c.ccx(controls[i],dirty[i-2],target if i==n-1 else dirty[i-1])
                c.ccx(controls[0],controls[1],dirty[0])
                for i in range(2,n-1):
                    c.ccx(controls[i],dirty[i-2],dirty[i-1])
            return
        u=(n+1)//2
        for _ in range(2):
            mcx(c,controls[:u],t,controls[u:]+[target])
            mcx(c,[t]+controls[u:],target,controls[:u])

def norm(c,X):
    c.tag('NORM')
    F=[None]*4
    # Compute only the nonzero part of the high shift later, using conditional swaps.
    for i,shift in ((3,16),(2,8),(1,4),(0,2)):
        F[i]=c.alloc(1)[0]
        bits=X[-shift:]
        for w in bits:c.x(w)
        mcx(c,bits,F[i],X[:-shift])
        for w in bits:c.x(w)
        for t in range(21-shift,-1,-1):c.cswap(F[i],X[t],X[t+shift])
    return F

def centre(c,m):
    X=list(range(22))
    F=norm(c,X)
    c.tag('ROOT')
    root.st_root(c,X,m)
    c.tag('CENTRE')
    root.st_centre(c,X,m)
    return F,X[:-m],X[-m:]

def tail_control(c,j,s,ref,v,rule):
    """Tail carry rounded with the sign at the second tapered row as a reference.
    Returns a literal and a self-contained list to undo its preparation."""
    if j==1:return s,[]
    if j==2:
        return s,[]
    if j in (3,4) or (rule==1 and j>4):
        # a ^ (s ^ ref) (a ^ b)
        i=len(c.ops)
        a,b=v[j-3],v[j-2]
        c.cx(ref,s)
        c.cx(a,b)
        w=c.and_compute(s,b)
        c.cx(a,b)
        c.cx(ref,s)
        c.cx(a,w)
        return w,c.mirror(c.ops[i:])
    if j==5 and rule!=2:
        i=len(c.ops)
        a,b=v[j-3],v[j-2]
        c.cx(s,a)
        c.cx(ref,a)
        c.x(a)
        c.x(b)
        w=c.and_compute(a,b)
        c.x(a)
        c.x(b)
        c.cx(ref,a)
        c.cx(s,a)
        c.x(w)
        return w,c.mirror(c.ops[i:])
    return v[j-2],[]

def row(c,tgt,s,src,t,ref,v,rule=0,inverse=False):
    if inverse:c.x(s)
    if t<0:
        if inverse:c.x(s)
        cin,undo=tail_control(c,-t,s,ref,v,rule)
        if inverse:c.x(s)
    else:
        cin,undo=None,[]
    frame(c,s,tgt)
    invert_cin=(t==-2)^(inverse and t in (-1,-2))
    if invert_cin:c.x(s)
    add(c,src,tgt,cin)
    if invert_cin:c.x(s)
    frame(c,s,tgt)
    if inverse:c.x(s)
    c.ops.extend(undo)
    if len(undo)>1:c.free_([cin])

def divide(c,R,v,top,s,g,rule=0,keep=False):
    """R is a signed integer, returned value is the signed digit floor of R*2^s/d.
    Extend the bottom lazily. Low scratch is uncomputed by repeating only operations
    modulo 2^g, since all incoming low bits are known. No quotient/remainder table."""
    m=len(v)
    src=[ONE]+v+[ONE]
    power=s-m-2+g
    assert power>=0
    ext=c.alloc(top+m+4-len(R))
    for w in ext:c.cx(R[-1],w)
    body=[None]*power+R+ext
    logs=[]
    signs=[]
    ref=None
    for t in range(top+power,g-3-m,-1):
        lo=max(0,t)
        high=t+m+3
        sig=body[high]
        assert sig is not None
        if body[lo] is None:body[lo]=c.alloc(1)[0]
        if t==-2:ref=sig
        reg=body[lo:high]
        op=src[lo-t:]
        signs.append(sig)
        row(c,reg,sig,op,t,ref,v,rule)
        if lo<g:logs.append((t,sig,op,lo))
    signs.append(body[g])
    if not keep:
        tag=c.tags[-1][1]
        c.tag(tag+'_REMAINDER')
        for t,sig,op,lo in reversed(logs):
            if t==0 and g==1:c.x(body[0])
            else:row(c,body[lo:g],sig,op,t,ref,v,rule,inverse=True)
        for w in body[power:g]:c.x(w) # The fixed midpoint digit, if present.
        c.free_(body[:g])
    for w in signs[1:]:c.x(w)
    return signs[::-1],body[:g]

def front(c,m,g1=2,g2=2,step=2,s1=None,rule=0):
    F,A0,v=centre(c,m)
    if s1 is None:s1=m+5
    scale=step.bit_length()-1
    s2=8+2*m-s1-scale
    c.tag('DIV1')
    T,_=divide(c,A0,v,19-2*m,s1,g1,rule)
    c.tag('DIV2')
    T=[c.alloc(1)[0]]+T
    for w in T:c.x(w)
    P,_=divide(c,T,v,26-m-s2-scale,s2-1,g2,rule)
    return F,v,P

def report(c):
    summary=[]
    marks=c.tags+[(len(c.ops),'finish',c.live)]
    for (a,tag,n),(b,_,_) in zip(marks,marks[1:]):
        f=c.ops[a:b]
        u=K.Circ.mirror_blocks(f,c.blocks)
        summary.append(dict(stage=tag,in_use=n,peak=c.stage_peaks[tag],forward=c.toffolis_exp(f),undo=c.toffolis_exp(u)))
    return summary

def check_front(m,**cfg):
    import model
    c=circuit(m)
    F,v,P=front(c,m,**cfg)
    print(m,cfg,c.peak,c.live,report(c),flush=True)
    x=np.r_[np.arange(1,1000),np.random.default_rng(42).integers(1,3133453,10011)]
    k,n,d,a,th,r1,p,r2=model.front(x,m,**cfg)
    sim=K.Sim(len(x),c.peak,seed=m)
    sim.set_word(range(22),x)
    for i,op in enumerate(c.ops):
        try:sim.run([op])
        except Exception:
            print('failed',i,op,c.tags,'nonzero free',[(w,int(sim.q[w].sum())) for w in c.free]);raise
    assert (sim.get_word(F)==k).all()
    assert (sim.get_word(v)==((d>>1)&((1<<m)-1))).all()
    o=sim.get_word(P,signed=True)
    assert (o==p).all(),(o[:10],p[:10],(o!=p).sum())
    assert not sim.q[c.free].any()
    sim.run(K.Circ.mirror_blocks(c.ops,c.blocks))
    assert not sim.sign.any() and not sim.q[22:].any() and np.array_equal(sim.get_word(range(22)),x)
    print('passed',len(x))

if __name__=='__main__':
    for m in (6,5):
        check_front(m)
        check_front(m,g1=3)
