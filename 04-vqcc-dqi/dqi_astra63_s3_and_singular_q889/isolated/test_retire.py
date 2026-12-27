# SPDX-License-Identifier: Apache-2.0
"""Unit test of the two-Toffoli final phase payment."""
import test_arithmetic as ta
import kickmix as km
import numpy as np
from pathlib import Path
import json
from retire_child import retire
from tower_inverse import quadratic_basis
def test():
    b=km.CircuitBuilder()
    x=b.create_quantum_register(6,'x_tower')
    w=b.create_quantum_register(3,'norm_inverse')
    d=quadratic_basis(6)['delta'];assert d==5
    retire(b,x[:3],x[3:],w,d)
    c=b.finish_circuit()
    assert c.num_qubits==9 and c.operation_statistics().num_toffoli_like==2
    f=km.GF2Field(3)
    def data(i):
        a,b=i&7,i>>3
        t=f.mul(a,a)^f.mul(a,b)^f.mul(5,f.mul(b,b))
        return f.invert(t) if t else 0
    values=ta.bit_matrix(np.arange(64,dtype=np.int64),6)
    inv=ta.bit_matrix(np.asarray(list(map(data,range(64))),dtype=np.int64),3)
    for seed in range(16):
        s=km.Simulator(batch_size=64,seed=seed)
        s.use_same_registers_as(c)
        s.write_across_shots(x,values);s.write_across_shots(w,inv)
        s.do(c)
        assert not s.read_across_shots(w).any()
        assert np.array_equal(s.read_across_shots(x),values)
        assert not s.read_phase_flipped_across_shots().any()
    for ext in ('kmx','kmb'):c.to_file('receipts/retire.'+ext,format=ext)
    row=dict(distinct=64,seeds=16,T=2,Q=9,value_errors=0,phase_errors=0,dirty=0)
    print(row)
    Path('receipts/retire.json').write_text(json.dumps(row,indent=2)+'\n')
if __name__=='__main__':test()