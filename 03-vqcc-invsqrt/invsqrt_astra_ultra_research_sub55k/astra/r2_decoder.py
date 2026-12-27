# SPDX-License-Identifier: Apache-2.0
"""Exact KMX on actual j=15 cut states. All phases in integer units of 2^-64 turns.
Reversible routing to a gain plus a preserved four-bit label uses single-target gates.
The central kernel is callable without the routing to measure the interaction alone.
"""
from r2_mixed_math import *
from gates import x as flip, cx, ccx, mc, boolean, leftrotate, HEADER
from fractions import Fraction
from functools import lru_cache
import io
W=list(range(15))
H=list(range(15,29))
G=H[4:]
K=list(range(29,33))
T=33;M=34
# Real Round 1 entry register has V=u-1. The signed decoder uses u. The mode
# tagged 'u' accepts u directly, while 'v' includes the physical conversion.
def angle(q,units):
    assert isinstance(units,int)
    z=Fraction(units,1<<63)
    assert Fraction.from_float(float(z))==z
    return 'Z_POW q%d %.64f'%(q,float(z))
def inc():
    return [op for i in reversed(range(15)) for op in mc(W[:i],W[i])]
def cut_input(k,h,u,mode='v'):
    return ((((u-(mode=='v'))&32767)|(h<<15)|(k<<29))).astype(U)
@lru_cache(None)
def tables():
    active=np.unpackbits(np.frombuffer(bytes.fromhex(json.load(open('r2_mixed_math.json'))['profile']['active_le_hex']),np.uint8),bitorder='little')
    hs=np.arange(1<<14,dtype=I)
    g,A=coeff(prefix_word(hs),r=28)
    p=np.full(1<<14,-1,dtype=I)
    used=np.zeros(1<<14,dtype=bool)
    # Make the low four label bits unchanged where possible. Empty entries
    # are filled to form an honest permutation on the entire 14-bit domain.
    for h in np.flatnonzero(active):
        a=int(g[h]-1024)<<4
        for i in range(16):
            val=a+((int(h)+i)&15)
            if not used[val]:
                p[h]=val;used[val]=True;break
        assert p[h]>=0
    missing=np.flatnonzero((p<0)&~used)
    used[missing]=True;p[missing]=missing
    p[p<0]=np.flatnonzero(~used)
    assert np.array_equal(np.sort(p),hs)
    A[active==0]=0
    return p,g,A
def route(p):
    """Recursively choose the first and last switches by coloring paths on
    pairs of wires with opposite colors at paired inputs and paired outputs."""
    N=len(p)
    if N==2:return [(0,np.array([p[0]],I))]
    inv=np.empty(N,I);inv[p]=np.arange(N)
    color=np.full(N,-1,I)
    for i in range(N):
        if color[i]!=-1:continue
        color[i]=i&1
        stack=[i]
        while stack:
            w=stack.pop()
            for v in (w^1,inv[p[w]^1]):
                if color[v]<0:
                    color[v]=1-color[w];stack.append(v)
                assert color[v]==1-color[w]
    first=color[::2]
    last=color[inv[::2]]
    subs=[route((p[np.flatnonzero(color==c)]>>1).copy()) for c in (0,1)]
    blocks=[(0,first)]
    for (i,u),(j,v) in zip(*subs):
        assert i==j
        z=np.empty(len(u)*2,I);z[::2]=u;z[1::2]=v
        blocks.append((i+1,z))
    return blocks+[(0,last)]
@lru_cache(None)
def routed():
    p,g,A=tables()
    blocks=route(p)
    # Symbolically check the full codebook, including all unused addresses.
    data=np.arange(len(p),dtype=I)
    for j,f in blocks:
        idx=(data&((1<<j)-1))|((data>>(j+1))<<j)
        data^=f[idx]<<j
    assert np.array_equal(data,p)
    return blocks
def encoder(reverse=False):
    for bit,f in (reversed(routed()) if reverse else routed()):
        q=H[:bit]+H[bit+1:]
        ops=boolean(f,q,H[bit],M)
        if ops:yield 'unroute' if reverse else 'route',ops[::-1] if reverse else ops
def scaled_phase(bit,step):
    # Equip each decimal exponent-specific phase with a separate equality.
    assert bit==T
    ops=[]
    for k in range(11):
        pad=[flip(w) for i,w in enumerate(K) if not k>>i&1]
        q=pad+mc(K+[T],M)
        ops+=q+[angle(M,step<<k)]+q[::-1]
    return ops
def intercept():
    _,_,A=tables()
    z=0
    for i in range(31):
        v=(A>>i)&1 if i<30 else 0
        a=boolean(z^v,H,T,M)
        if a:yield 'intercept lookup',a
        z=v
        if i<30 and np.any(v):yield 'intercept phase',scaled_phase(T,1<<(25+i))
@lru_cache(None)
def flag(i):
    # k in 0..10. Search the 32 values of the hidden truth table only.
    v=np.arange(16,dtype=I)>i
    def cand(d):
        t=v.astype(I);t[11:]=[(d>>j)&1 for j in range(5)]
        return boolean(t,K,M,T)
    return min(map(cand,range(32)),key=lambda a:(sum(q.startswith('CCX') for q in a),len(a)))
def mixed(measure=True):
    # Entry U signed, kept in 15 two's complement wires. Apply -G(U+2^14)2^(k-48).
    place=[flip(W[-1])]
    for i,w in enumerate(K):place+=leftrotate(W,1<<i,w)
    yield 'mixed rotate',place
    total=0
    def term(z,weight):
        # z*G=(1024+1023/2)z+sum(2^(j-1)(g_j-(z XOR g_j))).
        half=-(weight<<15)
        a=[angle(z,3071*half)]
        for j,q in enumerate(G):
            a.extend([cx(q,z),angle(z,-(half<<j)),cx(q,z)])
        return a
    for i,w in enumerate(W):
        total+=1<<i
        yield 'mixed direct',term(w,1<<i)
    for i in range(10):
        w=W[i]
        weight=32767<<i;total+=weight
        f=flag(i)
        a=f+[ccx(M,w,T)]+term(T,weight)
        if measure:a+=[f'HMR q{T} b{i}',f'CZ q{M} q{w} if b{i}']
        else:a+=[ccx(M,w,T)]
        yield 'mixed wrap',a+f[::-1]
    yield 'mixed bias',[angle(w,-(total<<(15+i))) for i,w in enumerate(G)]
    yield 'mixed unrotate',place[::-1]
def pipeline(measure=True,mode='v'):
    if mode=='v':yield 'center',inc()
    yield from intercept()
    yield from encoder()
    yield from mixed(measure)
    yield from encoder(True)
    if mode=='v':yield 'uncenter',inc()[::-1]
def text(ops):return '\n'.join(ops)+'\n'
def pack(src,km,seed=714):
    code=HEADER+text([op for t,ops in src for op in ops])
    c=km.Circuit(code)
    return code,c
def run():
    km=kickmix()
    # Full KMX measured at the mixed arithmetic boundary. Prefix coding
    # and phase loader have separate costs in the full replay receipt.
    code,c=pack(mixed(),km)
    s=c.operation_statistics()
    h=hashlib.sha256(code.encode()).hexdigest()
    stats=dict(Q=c.num_qubits,gates=len(c),products=int(s.num_toffoli_like),
            rotations=int(s.num_z_pow(min_clifford_hierarchy_level=4)),direct_t=int(s.num_t_like),
            kmx_sha256=h,measurements=c.num_bits)
    print(stats,flush=True)
    sim=km.Simulator(batch_size=8192,seed=518,counting_operations=True,debug_print=False)
    allq=km.array([km.q(i) for i in range(35)])
    sh=np.arange(35,dtype=U)[:,None]
    p,_,_=tables()
    out={};digest_state=hashlib.sha256()
    for xs in chunks(8192):
        k,_,y,h,u=trace(xs)
        g,A=coeff(y,r=28)
        a=cut_input(k,p[h],u,'u')
        assert np.array_equal(g-1024,p[h]>>4)
        inp=((a[None,:]>>sh)&1)!=0
        if len(xs)!=8192:sim=km.Simulator(batch_size=len(xs),seed=7142,counting_operations=True,debug_print=False)
        sim.clear_for_shot();sim.write_across_shots(allq,inp);sim.do(c)
        assert np.array_equal(sim.read_across_shots(allq),inp)
        def val(i):
            num,den=sim.read_shot_phase(i).as_integer_ratio()
            return ((((num<<64)//den)+1)>>1)&MASK
        z=np.fromiter(map(val,range(len(xs))),U,len(xs))
        intercept=A.astype(U)<<(25+k).astype(U)
        full=z+intercept
        assert np.array_equal(full,phase(k,g,A,u,28))
        check(out,xs,full,reference(xs))
        digest_state.update(full.astype('<u8').tobytes())
        if int(xs[0])%524288==1:print(out,peak(),round(time.perf_counter()-start,1),flush=True)
        assert peak()<470000000
    assert out['fails']==0 and out['count']==N
    record=dict(kernel=stats,checked=out,phase_hash=digest_state.hexdigest(),module=digest(km.__file__),
        method='Native mixed kernel on every encoded state, numerical intercept added separately, full circuit checked in r2_replay',
        isolated_cost=score(35,stats['products'],stats['rotations'],stats['direct_t'],out['margin_units']),
        restored_all_35=True,phase_mismatches=0)
    print(record)
    save('r2_decoder',record,['r2_decoder.py','r2_mixed_math.py','r2_mixed_math.json','r2_gain.py','gates.py','common.py'])
if __name__=='__main__':run()
