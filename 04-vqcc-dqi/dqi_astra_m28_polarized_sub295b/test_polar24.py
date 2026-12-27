# SPDX-License-Identifier: Apache-2.0
"""Native simulator check of the actual GF4 dirty-target fanout schedule."""
import json
from pathlib import Path
import numpy as np
import kickmix as km
import test_arithmetic  # immutable v12 field modules
from quantum_reciprocal import bit_matrix
import polar24
def check(m,n,shots=2048):
    b=km.CircuitBuilder()
    regs=[b.create_quantum_register(24,'word'+str(i)) for i in range(m+n+m*n)]
    x=regs[:m];y=regs[m:m+n];targets=[regs[m+n+i*n:m+n+(i+1)*n] for i in range(m)]
    polar24.emit(b,x,y,targets)
    circuit=b.finish_circuit()
    assert circuit.operation_statistics().num_toffoli_like==polar24.schedule(m,n)['gf4']
    assert circuit.num_qubits==24*len(regs)
    s=km.Simulator(batch_size=shots,seed=8356,counting_operations=True)
    s.use_same_registers_as(circuit)
    rng=np.random.default_rng(5760+100*m+n)
    words=rng.integers(1<<24,size=(len(regs),shots),dtype=np.int64)
    words[0,:576]=1<<(np.arange(576)//24)
    words[m,:576]=1<<(np.arange(576)%24)
    for r,w in zip(regs,words):s.write_across_shots(r,bit_matrix(w,24))
    s.do(circuit)
    for i in range(m):
        for j in range(n):
            words[m+n+i*n+j]^=np.array([polar24.gf.emul(int(a),int(c)) for a,c in zip(words[i],words[m+j])],dtype=np.int64)
    errors=np.zeros(shots,dtype=bool)
    for r,w in zip(regs,words):errors|=np.any(s.read_across_shots(r)!=bit_matrix(w,24),axis=0)
    phase=s.read_phase_flipped_across_shots()
    assert not errors.any() and not phase.any()
    return dict(m=m,n=n,T=circuit.operation_statistics().num_toffoli_like,ancillas=0,shots=shots,value_errors=int(errors.sum()),phase_errors=int(phase.sum()))
if __name__=='__main__':print(json.dumps([check(1,4),check(2,2),check(2,3),check(3,3)],indent=2))

