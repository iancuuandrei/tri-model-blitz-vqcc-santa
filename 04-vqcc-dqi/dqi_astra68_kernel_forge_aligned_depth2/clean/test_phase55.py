# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Direct Kickmix tests of the exact 59-T quotient, routing and rare fallback."""
import sys,json
from pathlib import Path
import numpy as np
import test_arithmetic as ta
import kickmix as km
from quantum_reciprocal import bit_matrix
root=Path(__file__).resolve().parent
src=root/'stack/conf_build/dqi_source/src/controller_work'
sys.path[:0]=[str(root/'stack/code')]+[str(src/p) for p in ('after_v3/blocks/v5_cubic_phase20','after_v3/blocks','after_c5/converter_width')]
import quotient_phase62,phase17_component
quotient_phase62.phase_trace_quotient_six=phase17_component.phase_trace_quotient_six
import multi_qphase
F=km.GF2Field(12)
def run(routing):
    b=km.CircuitBuilder()
    den=b.create_quantum_register(12,'den')
    nums=[b.create_quantum_register(12,f'x{i}') for i in range(3 if routing else 1)]
    if routing:
        masks=[b.create_classical_register(12,f'm{i}') for i in range(4)]
        extra=b.alloc_bits(12)
        b.bit_store(extra,False);b.cx(masks[-1],extra)
        multi_qphase.emit(b,den,list(zip(nums,masks)),extra)
    else:
        quotient_phase62.phase_inverse_trace_twelve(b,den,nums[0])
    c=b.finish_circuit()
    assert c.num_qubits==12*(1+len(nums))+21
    static=c.operation_statistics().num_toffoli_like
    assert static==(86 if routing else 59),static
    rng=np.random.default_rng(55017)
    m=4096
    samples=16*m
    x=np.arange(samples,dtype=np.int64)%m
    inv=np.array([F.invert(k) if k else 0 for k in range(m)],dtype=np.int64)[x]
    def mul(a,b):return np.array([F.mul(int(i),int(j))for i,j in zip(a,b)],dtype=np.int64)
    def dot(z):return np.array([int(t).bit_count()%2 for t in z],dtype=bool)
    bits=km.array([km.q(i) for i in range(c.num_qubits)])
    for seed in range(3):
        sim=km.Simulator(batch_size=samples,seed=seed,counting_operations=True)
        sim.use_same_registers_as(c)
        sim.write_across_shots(den,bit_matrix(x,12))
        y=rng.integers(4096,size=(len(nums),samples),dtype=np.int64)
        if routing:
            mask=rng.integers(1,4096,size=(4,samples),dtype=np.int64)
            for i in range(16):
                for j in range(4):
                    if not i>>j&1:mask[j,i*m:(i+1)*m]=0
            for reg,src in zip(masks,mask):sim.write_across_shots(reg,bit_matrix(src,12))
            want=dot(inv&mask[3])
            for i in range(3):want^=dot(mul(y[i],inv)&mask[i])
        else:
            for i in range(12):y[0,i*m:(i+1)*m]=1<<i
            val=mul(y[0],inv)
            tr=val.copy()
            for _ in range(11):val=mul(val,val);tr^=val
            assert np.max(tr)<=1
            want=tr.astype(bool)
        for reg,src in zip(nums,y):sim.write_across_shots(reg,bit_matrix(src,12))
        start=sim.read_across_shots(bits).copy()
        sim.do(c)
        assert np.array_equal(start,sim.read_across_shots(bits))
        assert not (want^sim.read_phase_flipped_across_shots()).any()
        if routing:
            for reg,src in zip(masks,mask):assert np.array_equal(sim.read_across_shots(reg),bit_matrix(src,12))
    return dict(routing=routing,seeds=3,shots_per_seed=samples,denominators=m,helpers=21,static_T=static,errors=0)
if __name__=='__main__':
    rows=[run(i) for i in (False,True)]
    print(rows)
    Path('receipts/phase55.json').write_text(json.dumps(rows,indent=2)+'\n')
