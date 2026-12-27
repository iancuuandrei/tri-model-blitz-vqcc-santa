# SPDX-License-Identifier: Apache-2.0
import test_arithmetic as ta
import sys,json
import numpy as np
from pathlib import Path
import kickmix as km
from quantum_reciprocal import bit_matrix
sys.path[:0]=[str(ta.src/'after_v3/audit/retained_child'),str(ta.src/'after_v3/k24')]
import quotient_phase84 as base
import phase6

def check(negative):
    b=km.CircuitBuilder()
    u=b.create_quantum_register(12,'u')
    targets=[(b.create_quantum_register(12,'t'+str(j)),b.create_classical_register(12,'mask'+str(j)),p) for j,p in enumerate((1,1,2))]
    phase6.phase(b,u,targets,base,negative)
    c=b.finish_circuit()
    assert c.num_qubits==60 and c.operation_statistics().num_toffoli_like==79
    ns=4096
    f=phase6.F
    rng=np.random.default_rng(550077)
    x=np.arange(ns,dtype=np.int64)
    Q=km.array([*u,*(q for w,m,_ in targets for q in w)])
    err=0
    for seed in range(3):
        sim=km.Simulator(batch_size=ns,seed=seed,counting_operations=True)
        sim.use_same_registers_as(c)
        sim.write_across_shots(u,bit_matrix(x,12))
        ph=np.zeros(ns,dtype=bool)
        for t,m,p in targets:
            y=rng.integers(4096,size=ns,dtype=np.int64)
            z=rng.integers(4096,size=ns,dtype=np.int64)
            if seed==1:z[:256]=0
            if seed==2:z[:12]=1<<np.arange(12)
            sim.write_across_shots(t,bit_matrix(y,12))
            sim.write_across_shots(m,bit_matrix(z,12))
            for j in range(ns):
                v=f.pow(f.invert(j),p) if j else 0
                ph[j]^=bool((f.mul(v,int(y[j]))&int(z[j])).bit_count()&1)
        before=sim.read_across_shots(Q).copy()
        sim.do(c)
        assert np.array_equal(before,sim.read_across_shots(Q))
        assert not sim.read_across_shots(km.array([km.q(i) for i in range(48,60)])).any()
        err+=int(np.sum(ph^sim.read_phase_flipped_across_shots()))
    assert bool(err)==negative
    return dict(negative_control=negative,shots=ns*3,value_or_scratch_errors=0,phase_errors=err,static_T=79,old_T=84,peak_scratch=12,ops=len(c))

if __name__=='__main__':
    data=[check(False),check(True)]
    print(data)
    (ta.root/'receipts/phase6.json').write_text(json.dumps(data,indent=2))

