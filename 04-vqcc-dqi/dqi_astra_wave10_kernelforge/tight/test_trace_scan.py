# SPDX-License-Identifier: Apache-2.0
"""Exact tests of trace equality, parity transport, conditional ladder and mask restoration."""
from pathlib import Path
import sys,json,random
import numpy as np
import kickmix as km
from trace_plan import cube_trace,chart,parity,bits,plan,simulate
from trace_scan import apply_chart,holes
root=Path(__file__).parent.resolve()
src=root/'stack/conf_build/dqi_source/src/controller_work'
sys.path[:0]=[str(src/p) for p in ('work/round2/milestone152/source','night_schedule','after_c5/arithmetic_t','night_c27/arithmetic','after_c5/extractor_width')]
from quantum_reciprocal import bit_matrix
def testcell():
    y=np.arange(4096,dtype=np.int64)
    s=np.array([1^cube_trace(int(x)) for x in y],dtype=np.int64)
    cases=0
    for incoming in (-1,4):
        b=km.CircuitBuilder()
        d=b.create_quantum_register(12,'D')
        v=b.create_quantum_register(12,'V')
        m=b.create_classical_register(12,'m')
        acc=b.create_quantum_register(14,'acc')
        piv=b.create_classical_register(14,'pivot')
        mem=b.create_classical_register(14,'members')
        spare=b.alloc_bits(3)
        lad=b.alloc_qubits(10)
        out=(1<<9)|(1<<12)
        apply_chart(b,d,v,m,lad,acc,out,incoming,(piv,mem,spare))
        circ=b.finish_circuit()
        assert circ.operation_statistics().num_toffoli_like==11
        for seed in range(5):
            rng=np.random.default_rng(seed)
            val=rng.integers(0,4096,size=len(y),dtype=np.int64)
            mask=rng.integers(0,4096,size=len(y),dtype=np.int64)
            mask[::7]=0
            mask[0]=[0,1,7,0xfff,4][seed];val[0]=[1,1,3,1,4][seed]
            p=[0,1<<6,1<<9,1<<12,1<<4][seed]
            M=0 if not p else ((1<<12)|(1<<1)|p)
            close=0 if incoming<0 else 1<<incoming
            init=rng.integers(0,1<<14,size=len(y),dtype=np.int64)&~close
            if close and p!=close:init^=s*close
            update=(out^(M if p&(out|close) else 0))&~close
            after=(init&~close)^(s*update)
            sim=km.Simulator(batch_size=len(y),seed=seed,counting_operations=True)
            sim.use_same_registers_as(circ)
            regs=[(d,12,y),(v,12,val),(m,12,mask),(piv,14,np.full_like(y,p)),(mem,14,np.full_like(y,M))]
            for reg,w,arr in regs+[(acc,14,init)]:sim.write_across_shots(reg,bit_matrix(arr,w))
            sim.do(circ)
            for reg,w,arr in regs+[(acc,14,after)]:
                assert np.array_equal(sim.read_across_shots(reg),bit_matrix(arr,w)),(reg,incoming,seed)
            assert not sim.read_across_shots(lad).any()
            expected=(y==0)&np.array([bool(parity(int(z))) for z in val&mask])
            assert np.array_equal(sim.read_phase_flipped_across_shots().reshape(-1),expected)
            cases+=len(y)
    return cases

def structural():
    out,close,checks=plan()
    regions,starts,ends=holes()
    assert len(checks)==241
    full=[m|(1<<f if f>=0 else 0) for m,f in zip(out,close)]
    # For every possible skip, differentiate the actual incidence matrix at
    # every point of the overlap, including both endpoints. Outside the
    # overlap the pre- and post-pivot rows are disjoint from the omitted part.
    switches=0
    for z,(l,r,p,f,M) in regions.items():
        assert close[r]==f and full[z]==M
        switches+=p!=f
        # The elementary map at z transports an arbitrary vector with P zero.
        for j in bits(M):
            if j==p:continue
            u=M^(1<<f) if j==f else 0
            u^=1<<j
            if (u>>p)&1:u^=1<<f
            assert not (u>>f)&1
            if j==f:assert u==M^(1<<f)
            else:assert u==1<<j
    rng=random.Random(135678)
    words=[rng.getrandbits(256) for _ in out]
    values=[0]*14
    for x in range(70,4096):
        if close[x]>=0:words[x]=values[close[x]]
        for j in bits(full[x]):values[j]^=words[x]
    assert not any(values)
    trials=chosen=0
    for n in [0,1,2,4,6,12,32,128,1000,4026]:
        for it in range(15):
            zeros=set(rng.sample(range(70,4096),n))
            current=None
            pivot=-1
            mask=0
            carried=[0]*14
            for x in range(70,4096):
                for z in starts.get(x,()):
                    if current is None and z in zeros:
                        current=z
                        l,r,P,F,mask=regions[z]
                        pivot=P
                        assert carried[P]==0
                        chosen+=1
                if current==x:
                    assert carried[P]==0
                    if P!=F:
                        for j in bits(mask^(1<<F)):carried[j]^=carried[F]
                        carried[F]^=carried[P]
                    pivot=F
                else:
                    change=mask if pivot>=0 and full[x]>>pivot&1 else 0
                    if close[x]>=0:
                        assert carried[close[x]]==(0 if pivot==close[x] else words[x]),(n,it,x)
                    for j in bits(full[x]^change):carried[j]^=words[x]
                    if close[x]>=0:assert not carried[close[x]]
                if current is not None and x==r:
                    current=None;pivot=-1;mask=0
            assert not any(carried) and current is None
            trials+=1
    return dict(checks=len(checks),single_omissions=len(regions),distinct_pivots=switches,
                packed_mask_trials=trials,packed_vector_bits=256,admitted_holes=chosen)
if __name__=='__main__':
    data=structural()
    data['physical_cell_cases']=testcell()
    data['simulation']=simulate()
    print({k:v for k,v in data.items() if k!='simulation'})
    (root/'receipts/trace_tests.json').write_text(json.dumps(data,indent=2))

