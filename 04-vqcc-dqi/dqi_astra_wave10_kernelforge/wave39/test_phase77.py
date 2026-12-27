# SPDX-License-Identifier: Apache-2.0
"""All source values with two sampled quotient-phase targets, including zero."""
import test_arithmetic as ta
import numpy as np
from pathlib import Path
import json
import kickmix as km
import phase6
from quantum_reciprocal import bit_matrix
def test(negative=False):
    b=km.CircuitBuilder()
    entry=b.create_quantum_register(12,'denominator')
    targets=[(b.create_quantum_register(12,'x'+str(i)),b.create_classical_register(12,'m'+str(i)),1) for i in range(2)]
    n0=b.num_allocated_qubits
    b.set_max_qubits(n0+12)
    # The retained-child branch is selected here. The other branch has its
    # own implementation in the parent and is never substituted by the test.
    phase6.phase(b,entry,targets,ta.nn,negative)
    circ=b.finish_circuit()
    assert circ.num_qubits==n0+12 and circ.operation_statistics().num_toffoli_like==77
    n=4096
    f=km.GF2Field(12)
    den=np.arange(n,dtype=np.int64)
    inv=[f.invert(i) if i else 0 for i in range(n)]
    errors=0
    for seed in range(8):
        sim=km.Simulator(batch_size=n,seed=seed)
        sim.use_same_registers_as(circ)
        sim.write_across_shots(entry,bit_matrix(den,12))
        rng=np.random.default_rng(1284+seed)
        expected=np.zeros(n,dtype=bool)
        for reg,mask,_ in targets:
            x=rng.integers(n,size=n);m=rng.integers(n,size=n)
            sim.write_across_shots(reg,bit_matrix(x,12))
            sim.write_across_shots(mask,bit_matrix(m,12))
            expected^=np.asarray([(f.mul(q,int(a))&int(c)).bit_count()&1 for q,a,c in zip(inv,x,m)],dtype=bool)
        wires=km.array([km.q(i) for i in range(circ.num_qubits)])
        before=sim.read_across_shots(wires).copy()
        sim.do(circ)
        assert np.array_equal(before,sim.read_across_shots(wires))
        errors+=int(np.sum(expected^sim.read_phase_flipped_across_shots()))
    assert bool(errors)==negative
    if not negative:circ.to_file('receipts/phase77.kmb',format='kmb')
    row=dict(sources=n,seeds=8,targets=2,negative=negative,phase_errors=errors,value_scratch_errors=0,T=77,helpers=12)
    print(row,flush=True)
    return row
if __name__=='__main__':
    Path('receipts/phase77.json').write_text(json.dumps([test(),test(True)],indent=2)+'\n')