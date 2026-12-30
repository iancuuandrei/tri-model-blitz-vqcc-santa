# SPDX-License-Identifier: Apache-2.0
"""A complete 36-qubit Kickmix oracle. Inject the coarse correction in
the middle of DIV2. Assemble the adjoint across the delayed scale code.
"""
from qrom import *
from rate import read,reference,offset,hashlib,math,json,sys
import outside as o
from bridge12 import tables12
from core import row
from binary import encode
from audit_cost import count
from functools import lru_cache
import argparse,struct
w=o.w
vt=o.vt
model=read(ARCH/'rethink_rate/bridge12.json')
o.W[:]=np.load(ARCH/'rethink_rate/W12.npy')
o.classes.cache_clear()
# Tables use unsigned physical addresses for signed t, H.
TRIPLE=3*np.roll(o.W,4096)
BASE=(TRIPLE.reshape(256,32).min(1)>>4)<<4
ETA=TRIPLE-np.repeat(BASE,32)
assert (0<=ETA).all() and (ETA<64).all()
HI=ETA>>4
LOW=ETA&15
@lru_cache(None)
def carry_thresholds():return tables12()[1]

def vanish(c,addr,bits,tab):
    # The value is still a function of controls which will be available
    # at this same cut on the return. Restore only once on that traversal.
    at=len(c.ops)
    marks=[c.hmr(x) for x in bits]
    def unmeasure():
        load(c,addr,bits,tab)
        for t,m in zip(bits,marks):c.z(t,m)
    c.install(at,unmeasure)
    c.free_(bits)

def addbase(c,addr,tgt,tab):
    # Little-endian slices of the block's translation, all added to the
    # same register. Carry-out is a physical bit in tgt.
    for j,k in ((6,2),(3,3),(0,3)):
        bits=c.alloc(k);d=(tab>>j)&((1<<k)-1)
        load(c,addr,bits,d)
        if len(tgt)-j<=5:plus(c,bits,tgt[j:])
        else:add0(c,bits,tgt[j:])
        vanish(c,addr,bits,d)

def minus(c,x,y):
    c.flip(y);add0(c,x,y);c.flip(y)

def cmp_chunks(c,z,tgt,parts):
    # Add a two's-complement negative word with an extra sign wire.
    # Return all lower bits, leaving just the comparison in tgt.
    assert not c.free or tgt not in c.free
    def step(i):
        if i==len(parts):return
        addr,tab,start,n=parts[i]
        reg=c.alloc(n);at=len(c.ops);load(c,addr,reg,tab)
        undo=c.mirror(c.ops[at:]);minus(c,reg,z[start:]+[tgt])
        if i+1==len(parts):
            add0(c,reg,z[start:])
            c.ops.extend(undo);c.free_(reg)
        else:
            c.ops.extend(undo);c.free_(reg)
            step(i+1)
            reg=c.alloc(n);at=len(c.ops);load(c,addr,reg,tab)
            undo=c.mirror(c.ops[at:]);add0(c,reg,z[start:])
            c.ops.extend(undo);c.free_(reg)
    step(0)

def outer_selector(c,U,tgt):
    Z=U[1:12];addr=U[:1]+U[12:]
    th=carry_thresholds()
    cmp_chunks(c,Z,tgt,[(addr,th>>i,i,n)for i,n in ((9,2),(6,3),(3,3),(0,3))])

def local_selector(c,U,tgt):
    # In a cell ending at j', a non-wrapping preimage exists iff
    # z0 == ETA(j') mod 2 and z >= ETA(j'). All other reachable words
    # come from j'-1. The equality case at the cyclic seam uses W12.
    addr=U[7:];z=U[1:7]
    h=c.alloc(2);start=len(c.ops);load(c,addr,h,HI)
    undo=c.mirror(c.ops[start:])
    minus(c,h,z[3:]+[tgt]);c.ops.extend(undo);c.free_(h)
    # The dirty parity wire becomes the high bit of the threshold.
    low=c.alloc(3);at=len(c.ops)
    load(c,addr,U[:1]+low,LOW)
    undo=c.mirror(c.ops[at:])
    minus(c,U[:1],z[5:]+[tgt]);minus(c,low,z+[tgt])
    add0(c,low,z);add0(c,U[:1],z[5:])
    c.ops.extend(undo);c.free_(low)
    h=c.alloc(2);start=len(c.ops);load(c,addr,h,HI)
    undo=c.mirror(c.ops[start:])
    add0(c,h,z[3:]);c.ops.extend(undo);c.free_(h)

def retire(c,U,tgt,fn):
    at=len(c.ops);bit=c.hmr(tgt)
    def rebuild():
        fn(c,U,tgt)
        c.z(tgt,bit)
    c.install(at,rebuild)
    c.free_([tgt])

def inject(c,P):
    # At i=-7, p[2] is still the next row sign. The top part of
    # 3W-B only changes p[3:6]. It is legal to combine it right now.
    c.tag('DIV2_TOP_OFFSET')
    roll=c.alloc()[0];t=P[6:];bits=c.alloc(2)
    load(c,t,bits,HI)
    plus(c,bits,P[3:6]+[roll])
    vanish(c,t,bits,HI)
    return roll

def finish(c,P,roll):
    c.tag('DIV2_LOW_OFFSET')
    slot=c.alloc()[0];U=[slot]+P
    t=P[6:];bits=c.alloc(3)
    load(c,t,[slot]+bits,LOW)
    plus(c,bits,P[:6]+[roll])
    vanish(c,t,bits,LOW>>1)
    c.tag('DIV2_CELL')
    carry=c.alloc()[0]
    plus(c,[],P[6:11]+[carry],cin=roll)
    c.tag('RECOVER_CELL')
    retire(c,U,roll,local_selector)
    c.tag('DIV2_BLOCK')
    addbase(c,P[11:],U[4:12]+[carry],BASE>>4)
    c.tag('INC8')
    plus(c,[],U[12:],cin=carry)
    c.tag('RECOVER_BLOCK')
    retire(c,U,carry,outer_selector)
    assert len(c.free)==6
    return U

def combined_stage(c,D,packing=None):
    # Adapted from new_linear/pair.py. Emit the real quotient rows,
    # including their virtual low input and residual-measurement debt.
    c.tag('DIV2_LINEAR')
    src=[ONE]+list(range(15,22))+[ONE];u=dict(enumerate(D))
    for i in range(8,-3,-1):
        lo=max(0,i);s=u[i+10]
        win=[u[j] for j in range(lo,i+10)]
        cin=None if i>=0 else s if i==-1 else src[1]
        row(c,s,src[lo-i:],win,cin)
    u[-1]=c.alloc()[0];c.xor(u[-1],u[8],src[1])
    for i in range(-3,-10,-1):
        s=u[i+10];win=[u[j] for j in range(-1,i+10)]
        j=-1-i;a,b=src[j-2],src[j-1]
        for x in win:c.xor(x,ONE,s)
        if a==ONE:c.x(s)
        else:c.cx(a,s)
        plus(c,[a]+src[j:],[b]+win,s)
        if a==ONE:c.x(s)
        else:c.cx(a,s)
        c.cx(s,b)
        for x in win:c.xor(x,ONE,s)
        if packing is not None:
            packing.row(c,D,i)
        elif i==-7:
            # Convert only the already emitted high word to positive
            # polarity. The next two signs still use the DIV2 convention.
            l=len(c.ops);c.flip(D[3:-1]);p=len(c.ops)
            c.roll=inject(c,D);q=len(c.ops)
            c.flip(D[3:-1]);r=len(c.ops)
            c.inject_cut=(l,p,q,r)
            c.tag('DIV2_LAST_TWO')
    c.tag('DIV2_RESIDUAL')
    at=len(c.ops);debt=c.hmr(u[-1])
    def restore():
        c.xor(u[-1],u[8],src[1])
        for i in range(-3,-10,-1):
            s=u[i+10];j=-1-i;a,b=src[j-2],src[j-1]
            c.xor(u[-1],a,src[j]);c.xor(b,a)
            c.ccx(s,b,u[-1]);c.xor(b,a)
        c.z(u[-1],debt)
    c.install(at,restore);c.free_([u[-1]])
    c.flip(D[:-1])
    return D

def create(fused=True,packing=None):
    saved=vt.second_stage
    try:
        if fused:vt.second_stage=lambda c,D:combined_stage(c,D,packing)
        c,P=vt.build(36)
    finally:vt.second_stage=saved
    c.variant='root'
    old=w.classes,w.coeff,o.reduced.TAPS
    try:
        w.classes=o.classes;w.coeff=dict(w.coeff,angles=[(1<<(28+i))+a for i,a in enumerate(model['fit']['delta'])])
        o.reduced.TAPS={}
        F=w.saturate(c,P)
        split_at=len(c.ops)
        if packing is None:
            roll=c.roll if fused else inject(c,P)
            U=finish(c,P,roll)
        else:
            U=packing.finish(c,P,fused)
        cut=len(c.ops)
        front_rev=c.rev(c.ops[split_at:cut])
        if packing is not None and fused:
            front_rev+=packing.undo(c,split_at)
        elif fused:
            l,p,q,r=c.inject_cut
            # Reverse the deposited high digits first. The original signed
            # quotient is then available for the residual and scale repairs.
            front_rev+=c.rev(c.ops[p:q])+c.rev(c.ops[r:split_at])+c.rev(c.ops[:l])
        else:front_rev+=c.rev(c.ops[:split_at])
        reg,close=w.top(c,U,F)
        main_rev=c.rev(c.ops[cut:])
        ep=w.end(c,F,reg);close()
        ledger=c.summary()
    finally:w.classes,w.coeff,o.reduced.TAPS=old
    entry,exit=w.front(c)
    ledger=[('NORM_ROOT_CENTRE',22,36,c.toffolis_exp(entry),c.toffolis_exp(exit))]+ledger
    sections=[entry+c.ops[:cut],c.ops[cut:]+main_rev,front_rev+exit]
    c.ops=sum(sections,[])
    assert c.toffolis_exp()==sum(g[3]+g[4] for g in ledger)
    return c,P,U,sections,dict(variant='integrated' if fused else 'after_div2',stages=ledger,endpoint=ep)

def verify(c,P,U,parts,n,seed=30):
    x=np.arange(1,n+1,dtype=np.int64)
    if n>256:
        x[256:]=np.random.default_rng(seed).integers(1,vt.N+1,n-256)
        x[-5:]=[400980,vt.N,1,2,3]
    k,q,p,u,y,r=o.nu(x)
    sim=K.Sim(n,36,seed=seed);sim.set_word(w.X,x);start=sim.q.copy()
    sim.run(parts[0])
    diff=sim.get_word(U,True)!=u
    assert not diff.any(),('conversion',list(zip(x[diff][:5],u[diff][:5],sim.get_word(U,True)[diff][:5])))
    assert not sim.q[sorted(set(range(36))-set(U+w.V+w.F0[:3]))].any()
    sim.run(parts[1]);sim.run(parts[2])
    word=w.pairroute.observable(y,k)
    expected=(word.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)
    for i,di in enumerate(model['fit']['delta']):
        expected+=(((word>>i)&1)*di).astype(np.uint64)
    diff=(sim.ang+(sim.sign.astype(np.uint64)<<63)-expected).view(np.int64)
    assert np.array_equal(start,sim.q),('data',np.flatnonzero((start!=sim.q).any(1))[:5])
    assert not diff.any(),('phase',x[diff!=0][:5])
    print('sample',n,'ok',flush=True)

def totals(c,doc):
    total=c.toffolis_exp()
    extra=total-model['outer']['price']-model['outer']['increment']
    ph=model['fit']['charge']
    doc.update(expected=total,phase=ph,margin=model['fit']['min_slack'],qubits=c.cap,
        expected_score=c.cap*(total+ph),over_existing=extra,conversion=extra+14.5,
        strict_limit=model['outer']['available'],overshoot=extra-model['outer']['available'])
    print(doc['variant'],total,extra,doc['expected_score'],flush=True)
    for name,l,peak,fw,bw in doc['stages']:
        if name.startswith(('DIV2','RECOVER','INC')):print(name,l,peak,fw,bw,flush=True)

def emit(c,doc,where):
    path=ROOT/where;path.mkdir(exist_ok=True)
    kmx='\n'.join(line for line in K.kmx_text(c,w.X).splitlines() if not (line.startswith('Z_POW')and line.endswith(' 0.0')))+'\n'
    f=path/'invsqrt.kmx'
    f.write_text(kmx,encoding='ascii',newline='\n')
    kmb=encode(kmx);(path/'invsqrt.kmb').write_bytes(kmb)
    n=struct.unpack_from('<I',kmb,20)[0]
    audit=count(f)
    assert n==36 and audit['expected']==doc['expected']
    assert audit['phases']['arbitrary']==33 and audit['phases']['direct_t']==1
    doc.update(sha256=hashlib.sha256(kmb).hexdigest(),kmx_sha256=hashlib.sha256(kmx.encode()).hexdigest(),
               audit=audit,operations=len(kmx.splitlines())-23)
    (path/'cost.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(n,doc['operations'],doc['sha256'],flush=True)

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--late',action='store_true');ap.add_argument('--sample',type=int,default=512)
    ap.add_argument('--measure',action='store_true');ap.add_argument('--folder',type=str)
    opt=ap.parse_args()
    c,p,u,groups,doc=create(not opt.late)
    totals(c,doc)
    if opt.sample:verify(c,p,u,groups,opt.sample)
    doc['sample']=opt.sample
    if not opt.measure:emit(c,doc,opt.folder or doc['variant'])
if __name__=='__main__':run()
