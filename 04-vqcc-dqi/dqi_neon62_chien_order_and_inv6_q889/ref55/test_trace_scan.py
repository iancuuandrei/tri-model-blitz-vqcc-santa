# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual mixed-quantum cell on all 4096 words, including inactive lanes."""
import numpy as np
from pathlib import Path
import sys,json
import kickmix as km
from trace_plan import cube_trace,chart,parity,bits
from trace_scan import cell
root=Path(__file__).parent.resolve()
src=root/'stack/conf_build/dqi_source/src/controller_work'
sys.path[:0]=[str(src/p) for p in ('work/round2/milestone152/source','night_schedule','after_c5/arithmetic_t','night_c27/arithmetic','after_c5/extractor_width')]
from quantum_reciprocal import bit_matrix
def test():
    b=km.CircuitBuilder()
    d=b.create_quantum_register(12,'D')
    v=b.create_quantum_register(12,'V')
    m=b.create_classical_register(12,'m')
    acc=b.create_quantum_register(14,'acc')
    lad=b.alloc_qubits(10)
    cell(b,d,v,m,lad,acc,(1<<9)|(1<<12),4)
    circ=b.finish_circuit()
    assert circ.operation_statistics().num_toffoli_like==10
    size=4096
    y=np.arange(size,dtype=np.int64)
    tests=0
    for seed in range(4):
        rng=np.random.default_rng(seed)
        val=rng.integers(0,4096,size=size,dtype=np.int64)
        mask=rng.integers(0,4096,size=size,dtype=np.int64)
        mask[::7]=0
        mask[0]=[0,1,7,0xfff][seed];val[0]=[1,1,3,1][seed]
        s=np.array([1^cube_trace(int(x)) for x in y],dtype=np.int64)
        accum=(rng.integers(0,1<<14,size=size,dtype=np.int64)&~16)^(s<<4)
        after=accum^(s*((1<<4)|(1<<9)|(1<<12)))
        sim=km.Simulator(batch_size=size,seed=seed,counting_operations=True)
        sim.use_same_registers_as(circ)
        for reg,w,arr in [(d,12,y),(v,12,val),(m,12,mask),(acc,14,accum)]:
            sim.write_across_shots(reg,bit_matrix(arr,w))
        sim.do(circ)
        for reg,w,arr in [(d,12,y),(v,12,val),(m,12,mask),(acc,14,after)]:
            assert np.array_equal(sim.read_across_shots(reg),bit_matrix(arr,w)),reg
        assert not sim.read_across_shots(lad).any()
        expected=(y==0)&np.array([bool(parity(int(z))) for z in val&mask])
        assert np.array_equal(sim.read_phase_flipped_across_shots().reshape(-1),expected)
        tests+=size
    print(json.dumps(dict(trials=tests,failures=0,cell_static=10,operands="endpoint with two simultaneous outgoing checks")))
if __name__=="__main__":test()
