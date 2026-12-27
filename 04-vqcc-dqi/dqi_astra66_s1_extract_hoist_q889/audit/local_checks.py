# SPDX-License-Identifier: Apache-2.0
"""Independent functional test of the actual fused S1 calls, including phase of the pending records."""
import numpy as np
from physical import *
from runner import A, O, ce, ext, endpoint, s1_dual
import time,logic
def parity(x):
    x=x^(x>>16);x=x^(x>>8);x=x^(x>>4)
    return (0x6996>>(x&15))&1
def lane(bits):
    return int.from_bytes(np.packbits(bits,bitorder="little").tobytes(),"little")
def trial(node,back,size=50512,drop=False):
    seed=660000+node*2+int(back)
    rng=np.random.default_rng(seed)
    b=Builder(size,seed+11000)
    entry=865 if back and node>=9 else 864
    regs=[b.alloc_qubits(24) for i in range(5)]
    rest=b.alloc_qubits(entry-120)
    idle=[b.rng.getrandbits(size) for w in rest]
    for w,z in zip(rest,idle):w.v=z
    inp=rng.integers(1<<24,size=(5,size),dtype=np.int32)
    inp[:,:8]=[0,1,1<<12,4095,(1<<24)-1,70,0,1<<23]
    inp[0,8:32]=1<<np.arange(24)
    inp[1,32:56]=1<<np.arange(24)
    inp[0,56:120]=0
    inp[1,120:184]=0
    inp[2,184:248]=0
    for reg,x in zip(regs,inp):put(reg,x)
    u,d,e=regs[:3];x,y,z=inp[:3]
    c0,c1=endpoint.chart(node)['c']
    r=sqrt(k(x,y))
    correction=k(c0|(c1<<12),r)^r^(r>>12)
    zc=z^correction
    want=inp.copy()
    t=kinv(x)
    if back:
        def masks(w):
            m=b.alloc_bits(w)
            v=rng.integers(1<<w,size=size,dtype=np.int32)
            v[:32]=0
            v[32:32+w]=1<<np.arange(w)
            put(m,v)
            return m,v
        scalar=None;constant=None
        if node==16:
            scalar,sm=masks(12)
            invnorm=k(t,t^(t>>12))
            sign=parity(invnorm&sm)
        else:
            constant,cm=masks(24)
            sign=parity(t&cm)
        pairs=[]
        for i in range(2 if node==16 else 4):
            q,v=masks(24)
            pairs.append((regs[i+1],q))
            sign^=parity(k(inp[i+1],t)&v)
        b.phase=lane(sign)
        s1_dual.finish(b,u,pairs,constant,scalar,node)
        if drop:b.phase^=lane(sign)
        for q,m0 in pairs:b.free(m0)
        b.free(scalar if scalar is not None else constant)
        want[2]=zc
        assert b.T==(293 if entry==864 else 294)
    else:
        rec,other=s1_dual.forward(O,b,u,d,e,node)
        assert other is None and b.cb==72
        for mask,v in ((A.source_mask(rec.old_source),x),(rec.old_first.old_target_mask,y),(rec.old_second.old_target_mask,zc)):
            if not (drop and v is zc):b.phase^=lane(parity(get(mask,size)&v))
        A.free_source_masks(b,rec.old_source)
        A.free_product_mask(b,rec.old_first);A.free_product_mask(b,rec.old_second)
        want[0]=t;want[1]=k(y,t);want[2]=k(zc,t)
        assert b.T==444
    assert b.num_allocated_qubits==entry and not b.cb and not b.stack
    err=0
    for w,v in zip(rest,idle):err|=w.v^v
    for reg,v in zip(regs,want):err|=lane(get(reg,size)!=v)
    out=dict(node=node,back=back,seed=seed,mask_seed=seed+11000,n=size,zero_denominators=int((x==0).sum()),
        T=b.T,entry=entry,Q=b.peak,value_errors=err.bit_count(),scratch_errors=b.errors.bit_count(),
        phase_errors=b.phase.bit_count(),negative=drop)
    print(out,flush=True)
    assert not (err or b.errors)
    if drop:assert b.phase.bit_count()>0
    else:assert not b.phase
    return out
if __name__=='__main__':
    allchecks=[trial(i,back) for back in (False,True) for i in range(7,17 if back else 16)]
    controls=[trial(9,back,1024,True) for back in (False,True)]
    (W/'dual_checks.json').write_text(json.dumps(dict(tensor_basis=576,endpoint_basis_per_chart=576,
        cases=allchecks,controls=controls,peak_rss_decimal_MB=logic.peak_mb()),indent=2))
