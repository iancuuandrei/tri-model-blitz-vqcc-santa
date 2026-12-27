# SPDX-License-Identifier: Apache-2.0
"""Check all 64 inputs and all 4 incoming zero-debt patterns in the 20-T path."""
import test_arithmetic as ta
import kickmix as km
import numpy as np
from pathlib import Path
import sys,json
from quantum_reciprocal import bit_matrix
from tower_inverse import apply_inplace_linear as change,quadratic_basis
from inverse20 import inverse20
sys.path.insert(0,str(Path(__file__).parent/'stack/fixed_input/runs/20261119T020000Z-dqi-peak'))
from norm_zero_payment import at_inverse
def run():
    b=km.CircuitBuilder()
    x=b.create_quantum_register(6,'x')
    c=b.create_classical_register(2,'incoming')
    b.set_max_qubits(18)
    z=b.alloc_qubits(6)
    b.cx(x,z)
    m=b.alloc_bits(2);b.bit_store(m,False);b.cx(c,m)
    with at_inverse([m[:1],m[1:]],False,True):
        a,d=inverse20(b,z)
    change(b,x,quadratic_basis(6)['to_tower'])
    b.cz(x[:3],a);b.cz(x[3:],d);b.free(a);b.free(d)
    change(b,x,quadratic_basis(6)['from_tower'])
    circ=b.finish_circuit()
    assert circ.operation_statistics().num_toffoli_like==20 and circ.num_qubits==18
    f=km.GF2Field(6)
    inp=np.arange(256,dtype=np.int64)
    vals=inp&63
    out=np.asarray([f.invert(int(v)) if v else 0 for v in vals],dtype=np.int64)
    phi=((vals==0)&(((inp>>6)^(inp>>7))&1==1))
    other=[km.q(i) for i in range(18) if km.q(i) not in [*x,*z]]
    for seed in range(16):
        s=km.Simulator(batch_size=256,seed=seed,counting_operations=True)
        s.use_same_registers_as(circ)
        s.write_across_shots(x,bit_matrix(vals,6));s.write_across_shots(c,bit_matrix(inp>>6,2))
        s.do(circ)
        assert np.array_equal(s.read_across_shots(x),bit_matrix(vals,6))
        assert np.array_equal(s.read_across_shots(z),bit_matrix(out,6))
        assert not s.read_across_shots(other).any()
        assert np.array_equal(s.read_phase_flipped_across_shots(),phi)
    row=dict(value_errors=0,phase_errors=0,dirty=0,T=20,Q=18,inputs=64,debt_patterns=4,seeds=16)
    circ.to_file('receipts/fused.kmx',format='kmx')
    print(row);Path('receipts/fused.json').write_text(json.dumps(row,indent=2)+'\n')
if __name__=='__main__':run()