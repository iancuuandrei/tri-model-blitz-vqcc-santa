"""Paired inverse-root correction on a genuinely occupied register file.

P is signed 19-bit and becomes U[1:20] in place. U[0] is one additional line.
The other lines (divisor and scale) may be borrowed but have arbitrary input.
"""
from primitives import *
data=json.loads((NXT/'candidate.json').read_text())
T,D=(np.array(data[v],dtype=np.int64) for v in ['T','D'])
I=np.arange(256,dtype=np.int64)
B=32+((3*I+1)>>2)+D
# Combine a constant from the parity rounding with the high offset.
BASE=(T>>1)+2

def operand(j,i,e,patch=True):
    """Sign is applied outside this function. e=K_j XOR K_(j+1)."""
    slope=B[i] if patch else 32+((3*i+1)>>2)
    v=(16<<j)-1-2*(slope>>(4-j))
    h=((3-2*e)*v+1-2*((slope>>(3-j))&1))//2
    return h+(2*(1-2*e) if j==0 else 0)

def oracle(p):
    # Independent four-row expression from the numerical study.
    k=(p>>7)&15;i=(p>>11)+128
    vals=T[i]+8*(1-(k&1))
    for j in range(4):
        for l in range(4-j,8):
            vals+=(1-2*(((B[i]>>l)^(k>>j))&1))<<(l+j-4)
    return 2*p+2*(vals>>4)+(k&1)

def traces(p):
    k=(p>>7)&15;i=(p>>11)+128
    val=(p%128)*8+BASE[i]
    out=[val]
    for j in (0,2):
        hi=(k>>(j+1))&1
        val=val+(1-2*hi)*operand(j,i,hi^((k>>j)&1))
        out.append(val)
    return out

@lru_cache(None)
def carry_data(after):
    # On either side of the lift the folded 6-bit magnitude, bit U7 and
    # parity of the carry suffice. Include wraparound, even off-domain.
    p=np.arange(-262144,262144,dtype=np.int64)
    u=oracle(p)
    C=(u>>8)-(p>>7)
    v=(((u+524288)&1048575)-524288)>>1 if after else p
    folded=(v^(v>>18))>>12
    key=folded+((u>>1)&64)+((C&1)<<7)
    a=np.full(256,-1,np.int64);a[key]=C>>1
    assert np.array_equal(a[key],C>>1)
    return tuple(map(int,a))

def complete(xs):
    # Solve partial truth tables on only the care set over GF(2).
    # Favour low-degree shared monomials, and do not compute unused cells.
    idx=[i for i,w in enumerate(xs) if w>=0];rank={}
    for mask in sorted(range(256),key=lambda j:(j.bit_count(),j)):
        col=sum((1<<i) for i in idx if (i&mask)==mask)
        base=1<<mask
        while col:
            k=col.bit_length()-1
            if k not in rank:rank[k]=(col,base);break
            r,t=rank[k];col^=r;base^=t
        if len(rank)==len(idx):break
    ans=[0]*256
    for j in range(3):
        vec=sum((1<<i) for i in idx if xs[i]>>j&1)
        while vec:
            col,basis=rank[vec.bit_length()-1];vec^=col
            while basis:
                a=basis.bit_length()-1;basis^=1<<a;ans[a]^=1<<j
    tab=anf(ans)
    assert all(tab[i]==xs[i] for i in idx)
    return tab

def lift_table(c,P,c0,ext,after):
    a=P[12:18]
    for w in a:c.cx(P[18],w)
    lookup(c,a+[P[6],c0],ext,complete(carry_data(after)))
    for w in a:c.cx(P[18],w)

def lift(c,P,c0):
    c.tag('LIFT_IN')
    ext=c.alloc(3)
    lift_table(c,P,c0,ext,False)
    c.tag('LIFT_ADD')
    add_mod(c,[c0]+ext,P[7:])
    c.tag('LIFT_RESTORE')
    at=len(c.ops)
    debt=[c.hmr(w) for w in ext]
    def undo():
        lift_table(c,P,c0,ext,True)
        for w,m in zip(ext,debt):c.z(w,m)
    c.install(at,undo);c.free_(ext)
    c.cx(P[7],c0)
    return [c0]+P

def patch_pair(c,j,idx,e,target):
    # The only two exceptional prefix coefficients. The case e=1 on
    # prefix 106 needs no change, and the change for 50 is -1-2*(1-e) at j=2.
    for i in (50,106):
        neg=[w for bit,w in enumerate(idx) if not (i>>bit)&1];c.flip(neg)
        t=c.alloc()[0];at=len(c.ops)
        product(c,idx,t,dirty(c,idx+[t],6))
        undo=c.mirror(c.ops[at:])
        if i==50:
            c.flip(target);add_mod(c,[t],target);c.flip(target)
        if i==106 or j==2:
            c.x(e)
            w=c.and_compute(t,e)
            c.flip(target[1:]);add_mod(c,[w],target[1:]);c.flip(target[1:])
            c.and_erase(t,e,w);c.x(e)
        c.ops.extend(undo);c.free_([t]);c.flip(neg)

def chunks(c,idx,k,j,tgt):
    # The subwords of a single signed pair depend on disjoint pieces of
    # I and the same selector. The second pass covers the coefficient patches.
    e,s=k[j:j+2]
    c.cx(s,e)
    for w in tgt:c.cx(s,w)
    cut=6-j
    hi,lo=idx[cut:],idx[:cut]
    a=np.arange(2<<len(hi));b=np.arange(2<<len(lo))
    upper=operand(j,(a%(1<<len(hi)))<<cut,a>>len(hi),False)
    lower=operand(j,b%(1<<len(lo)),b>>len(lo),False)-operand(j,0,b>>len(lo),False)
    # Round-trip sanity of the compiled arithmetic split.
    for sel in (0,1):
        assert np.array_equal(upper[(I>>cut)+(sel<<len(hi))]+lower[(I%(1<<len(lo)))+(sel<<len(lo))],operand(j,I,sel,False))
    add_table(c,hi+[e],tgt,upper)
    add_table(c,lo+[e],tgt,lower)
    patch_pair(c,j,idx,e,tgt)
    for w in tgt:c.cx(s,w)
    c.cx(s,e)

def direct(c,idx,k,j,tgt):
    # Direct selected-pair coefficients. Keep the two accumulations separate.
    e,s=k[j:j+2]
    c.cx(s,e)
    for w in tgt:c.cx(s,w)
    add_table(c,idx+[e],tgt,np.r_[operand(j,I,0),operand(j,I,1)])
    for w in tgt:c.cx(s,w)
    c.cx(s,e)

def dc_init(c,idx,G):
    lookup(c,idx,G,BASE)

def build_narrow(c,P,pair=chunks):
    assert len(P)==19 and len(c.free)>=6
    idx=P[11:];k=P[7:11]
    c.tag('T_HIGH')
    c.x(P[-1])                   # signed prefix to 0..255
    carry=c.alloc()[0];top=P[:7]+[carry]
    add_table(c,idx,top,BASE>>3,chunk=min(4,len(c.free)))
    c.tag('T_LOW')
    frac=c.alloc(3)
    dc_init(c,idx,frac)
    tgt=frac+top
    for j in (0,2):
        c.tag('PAIR'+str(j))
        pair(c,idx,k,j,tgt)
    c.tag('FRACTION_RESTORE')
    at=len(c.ops)
    debt=[c.hmr(w) for w in frac]
    def undo():
        # Rebuild just the low 3 columns before the inverse. The residual
        # and its measurement signs are both restored by this short path.
        dc_init(c,idx,frac)
        c.repairing=True
        for j in (0,2):pair(c,idx,k,j,frac)
        c.repairing=False
        for w,m in zip(frac,debt):c.z(w,m)
    c.install(at,undo);c.free_(frac)
    c.x(P[-1])
    return lift(c,P,carry)

def module(width,scalebits=3,func=build_narrow):
    P=list(range(19))
    c=blank(width,range(26+scalebits));c.tag('ENTER')
    U=func(c,P)
    assert c.live==27+scalebits and set(c.free).isdisjoint(U)
    return c,P,U

def testprobe(width,scalebits,func=build_narrow,samples=1024):
    c,P,U=module(width,scalebits,func)
    a=c.summary()
    print(a,flush=True)
    ops=c.ops;rev=c.rev(ops)
    print('stages',sum(v[3]+v[4] for v in a),'products',c.toffolis_exp()+c.toffolis_exp(rev),'ops',len(ops),len(rev),flush=True)
    sim=K.Sim(samples,width);rng=np.random.default_rng(42)
    sim.q[:26+scalebits]=rng.integers(0,2,(26+scalebits,samples))
    p=sim.get_word(P,True);initial=sim.q.copy()
    expect=traces(p)
    marks=c.tags+[(len(ops),'END',0)]
    for (i,key,_),(j,_,_) in zip(marks,marks[1:]):
        sim.run(ops[i:j])
        if key in ['T_LOW','PAIR0','PAIR2']:
            G=sim.get_word(P[:7])
            col=expect[['T_LOW','PAIR0','PAIR2'].index(key)]
            assert np.array_equal(G,(col>>3)&127),(key,np.flatnonzero(G!=((col>>3)&127))[:5])
    assert np.array_equal(sim.get_word(U),oracle(p)&1048575)
    assert not sim.q[c.free].any() and np.array_equal(initial[19:26+scalebits],sim.q[19:26+scalebits])
    sim.run(rev)
    assert np.array_equal(sim.q,initial) and not sim.sign.any() and not sim.ang.any()
    print('passed',samples,flush=True)
if __name__=='__main__':testprobe(36,3)

