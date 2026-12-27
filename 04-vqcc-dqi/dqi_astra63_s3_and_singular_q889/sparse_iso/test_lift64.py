# SPDX-License-Identifier: Apache-2.0
"""Every GF(4096) input in the actual deferred mask convention."""
import test_arithmetic as ta
import lift64
import kickmix as km
import numpy as np
from tower_inverse import apply_inplace_linear as change,quadratic_basis
from pathlib import Path
import json
def run():
    b=km.CircuitBuilder()
    b.set_max_qubits(37)
    x=b.create_quantum_register(12,'x');z=b.alloc_qubits(12)
    b.cx(x,z)
    a,d=lift64.inverse12(b,z)
    change(b,x,quadratic_basis(12)['to_tower'])
    b.cz(a,x[:6]);b.cz(d,x[6:]);b.free(a);b.free(d)
    change(b,x,quadratic_basis(12)['from_tower'])
    c=b.finish_circuit()
    assert c.num_qubits==37 and c.operation_statistics().num_toffoli_like==63
    F=km.GF2Field(12)
    values=np.arange(4096,dtype=np.int64)
    expected=ta.bit_matrix(np.asarray([F.invert(int(u)) if u else 0 for u in values],dtype=np.int64),12)
    before=ta.bit_matrix(values,12)
    for seed in range(8):
        s=km.Simulator(batch_size=len(values),seed=seed,counting_operations=True)
        s.use_same_registers_as(c)
        s.write_across_shots(x,before);s.do(c)
        assert np.array_equal(before,s.read_across_shots(x))
        assert np.array_equal(expected,s.read_across_shots(z))
        assert not s.read_across_shots([km.q(i) for i in range(24,37)]).any()
        assert not s.read_phase_flipped_across_shots().any()
    row=dict(T=63,extra=13,Q=37,place=lift64.plan()[-1],distinct=4096,seeds=8,value_errors=0,phase_errors=0,dirty=0)
    print(row)
    Path('receipts/lift64.json').write_text(json.dumps(row,indent=2)+'\n')
    for ext in ('kmx','kmb'):c.to_file('receipts/lift64.'+ext,format=ext)
if __name__=='__main__':run()