# SPDX-License-Identifier: Apache-2.0
"""ANF output loading, one-pass phase repair with a stored and a streamed bank.
No externally generated quantum circuit is used."""
from common import *
from one_div import K,Tape,ONE,plus,row,km,shift
def anf(values):
    out=list(map(int,values));k=len(out).bit_length()-1
    assert len(out)==1<<k
    for j in range(k):
        for i in range(len(out)):
            if (i>>j)&1:out[i]^=out[i^(1<<j)]
    return out
def monomials(c,addr,emit,prev=None,mask=0,start=0):
    emit(mask,prev)
    for j in range(start,len(addr)):
        t=addr[j] if prev is None else c.and_compute(prev,addr[j])
        monomials(c,addr,emit,t,mask|(1<<j),j+1)
        if prev is not None:c.and_erase(prev,addr[j],t)
def lookup(c,addr,wires,values,L=None):
    k=len(addr);L=(k//2 if L is None else L)
    assert len(values)==1<<k and max(values)<1<<len(wires)
    coef=anf(values);assert anf(coef)==list(values)
    def writeout(m,ctrl):
        v=coef[m]
        while v:
            a=v&-v;i=a.bit_length()-1;v-=a
            if ctrl is None:c.x(wires[i])
            else:c.cx(ctrl,wires[i])
    start=len(c.ops)
    monomials(c,addr,writeout)
    def undo():
        marks=[c.hmr(w) for w in wires]
        c.free_(wires)
        bank=[None];edges=[]
        for j,q in enumerate(addr[:L]):
            bank.append(q)
            for i in range(1,1<<j):
                w=c.and_compute(bank[i],q)
                bank.append(w);edges.append((bank[i],q,w))
        assert len(bank)==1<<L
        def sign(mask,r):
            for m,l in enumerate(bank):
                v=coef[m|(mask<<L)]
                while v:
                    a=v&-v;mb=marks[a.bit_length()-1];v-=a
                    if r is not None and l is not None:c.cz(l,r,mb)
                    elif r is not None:c.z(r,mb)
                    elif l is not None:c.z(l,mb)
                    else:c.neg(mb)
        monomials(c,addr[L:],sign)
        for e in reversed(edges):c.and_erase(*e)
        c.reclaim(wires)
    c.install(start,undo)
def signed_product(c,A,x):
    """-unsigned(A) * signed(x) with only one signed row per digit."""
    n=len(x);m=len(A)
    out=c.alloc(n+m+1)
    for a,b in zip(A,out):c.xor(b,a)
    for j,s in enumerate(x):
        if j:c.cx(out[j+m],out[j+m+1])
        if j<n-1:c.x(s)
        row(c,s,A,out[j:j+m+2])
        if j<n-1:c.x(s)
    # 1+sum_{j=0}^{n-2}(1-2x_j)2^j+(2x_s-1)2^s = -2x.
    # The low wire is exactly zero and can be re-used.
    c.free_(out[:1])
    return out[1:]
def divide(c,Z,d):
    """Return signed floor quotient with the starting sign retained at the top."""
    n=len(d);h=len(Z)-n
    assert h>0
    rem=Z+c.alloc(1);c.cx(rem[-2],rem[-1])
    for i in reversed(range(h)):
        row(c,rem[i+n+1],d,rem[i:i+n+1])
    q=rem[n:];c.flip(q[:-1])
    return q
def sext(x,n):
    return (x+[x[-1]]*n)[:n]
def normalize(c,two=True):
    # Small exponents enter the low end of the shift register.
    q=list(range(22));counts=c.alloc(5 if two else 4)
    for j in reversed(range(len(counts))):
        d=(1 if two else 2)<<j
        ls=q[-d:];c.flip(ls)
        if d==1:c.cx(ls[0],counts[j])
        else:
            chain=[ls[0]]
            for x in ls[1:-1]:chain.append(c.and_compute(chain[-1],x))
            c.ccx(chain[-1],ls[-1],counts[j])
            for x in reversed(ls[1:-1]):
                z=chain.pop()
                c.and_erase(chain[-1],x,z)
        c.flip(ls)
        shift(c,q,d,counts[j])
    return q,counts
def scale(c,y,p,step=2,maxdelta=10):
    z=y+c.alloc(maxdelta)
    for j,a in enumerate(p):
        d=step<<j
        shift(c,z[:len(y)+min(2*d-step,maxdelta)],d,a)
    return z
def finish(c,z,r31=False,off=16):
    import wildpalette
    assert len(z)>=35
    if r31:
        c.tag('palette_encoder')
        v,_,pal,_=wildpalette.tables(off)
        h=c.alloc(8)
        lookup(c,z[:6]+z[29:32],h,v.tolist(),4)
    cleanup=c.rev(c.ops)
    stages=[]
    for (i,key,n),(j,_,_) in zip(c.tags,c.tags[1:]+[(len(c.ops),'',0)]):
        sub=c.ops[i:j]
        stages.append(dict(stage=key,entry=n,peak=c.stage_peaks[key],forward=c.toffolis_exp(sub),reverse=c.toffolis_exp(c.rev(sub))))
    if r31:
        for j in range(6,29):c.zp(z[j],1<<(29+j))
        for w,a in zip(h,pal):c.zp(w,int(a)<<29)
        c.zp(z[31],1<<61)
        for j in range(32,35):c.zp(z[j],1<<(29+j))
    else:
        for j in range(35):c.zp(z[j],1<<(29+j))
    c.ops.extend(cleanup)
    assert c.toffolis_exp()==sum(t['forward']+t['reverse'] for t in stages)
    code=K.kmx_text(c,list(range(22)))
    cc=km.Circuit(code)
    return cc,dict(Q=cc.num_qubits,peak=c.peak,max_width=c.cap,products=c.toffolis_exp(),stages=stages,
                   static_products=cc.operation_statistics().num_toffoli_like,ops=len(cc),
                   kmx_sha256=digest(code.encode('ascii')),lib_sha256=sha(__file__))
def dry(cc,expected):
    small=np.unique(np.r_[np.arange(1,2050),[2**i+j for i in range(1,22) for j in (-1,0,1)],np.random.default_rng(42).integers(1,N+1,6144)])
    xq,anc=official().validate_registers(cc,official().ProblemSpecInvSqrt.for_n_p(10))
    sim=km.Simulator(batch_size=len(small),debug_print=False,counting_operations=True,seed=182)
    inp=official().to_bits(small.astype(U),22);sim.clear_for_shot();sim.write_across_shots(xq,inp);sim.do(cc)
    assert np.array_equal(inp,sim.read_across_shots(xq)) and not sim.read_across_shots(anc).any()
    want=expected(small)
    vals=np.fromiter((official().half_turns_to_units(sim.read_shot_phase(i)) for i in range(len(small))),U,len(small))
    k=np.flatnonzero(vals!=want)
    assert not len(k),[(int(small[i]),int(vals[i]),int(want[i]),int((vals[i:i+1]-want[i:i+1]).view(I)[0])>>29) for i in k[:12]]
def test(name,cc,info,expected,details,quick=False):
    print(name,info['Q'],info['products'],[(t['stage'],t['forward'],t['reverse']) for t in info['stages']],flush=True)
    dry(cc,expected)
    if quick:return
    d=native(cc,expected=expected)
    print(name,d['status'],d['min_margin'],d['score'],d['phase_disagreement'],d['direct_T'],d['rotations'],flush=True)
    assert d['status']=='PASS'
    write(name,dict(scheme=details,measured=d,emitter=info,analytical_score=info['Q']*(info['products']+d['rotation_eq']+d['direct_T']/4)))
