# SPDX-License-Identifier: Apache-2.0
"""Full input tests, with source-copy and deferred parent interfaces."""
from pathlib import Path
import json
import test_arithmetic  # provision the tower imports
import numpy as np
import kickmix as km
from quantum_reciprocal import bit_matrix
from tower_inverse import quadratic_basis,apply_inplace_linear as change,init_norm
import nested_norm_inverse as nn
def run(parent):
    b=km.CircuitBuilder()
    n=12 if parent else 6
    src=b.create_quantum_register(n,'x')
    if parent:
        d=quadratic_basis(12)['delta']
        word=init_norm(b,src[:6],src[6:],d)
    else:
        word=b.alloc_qubits(6)
        b.cx(src,word)
    b.set_max_qubits(n+17)
    from reduced17 import deferred17
    masks=deferred17(b,word)
    if parent:
        nn.repay_norm_entry(b,src[:6],src[6:],d,masks)
    else:
        change(b,src,quadratic_basis(6)['to_tower'])
        b.cz(src[:3],masks[0])
        b.cz(src[3:],masks[1])
        for a in masks:b.free(a)
        change(b,src,quadratic_basis(6)['from_tower'])
    c=b.finish_circuit()
    assert c.num_qubits==n+17
    assert c.operation_statistics().num_toffoli_like==17+15*parent
    f=km.GF2Field(6)
    def expect(i):
        if parent:
            a,r=i&63,i>>6
            i=f.mul(a,a)^f.mul(a,r)^f.mul(d,f.mul(r,r))
        return f.invert(i) if i else 0
    data=np.arange(1<<n,dtype=np.int64)
    xs=bit_matrix(data,n)
    ys=bit_matrix(np.array([expect(int(i)) for i in data],dtype=np.int64),6)
    anc=[km.q(i) for i in range(c.num_qubits) if km.q(i) not in [*src,*word]]
    phase=0
    for seed in range(8):
        sim=km.Simulator(batch_size=len(data),seed=seed,counting_operations=True)
        sim.use_same_registers_as(c)
        sim.write_across_shots(src,xs)
        sim.do(c)
        assert np.array_equal(sim.read_across_shots(src),xs)
        assert np.array_equal(sim.read_across_shots(word),ys),np.where(sim.read_across_shots(word)!=ys)
        assert not sim.read_across_shots(anc).any()
        phase+=int(np.sum(sim.read_phase_flipped_across_shots()))
    assert phase==0
    for ext in ('kmx','kmb'):
        c.to_file(str(Path('receipts')/(('parent' if parent else 'inv6')+'r.'+ext)),format=ext)
    row=dict(parent=parent,negative=False,distinct=len(data),seeds=8,value_errors=0,phase_errors=phase,dirty=0,T=c.operation_statistics().num_toffoli_like,Q=c.num_qubits)
    print(row,flush=True)
    return row

def fresh(negative=False):
    from reduced17 import reduced17
    b=km.CircuitBuilder()
    src=b.create_quantum_register(6,'x')
    b.set_max_qubits(17)
    target=reduced17(b,src,negative)
    circ=b.finish_circuit()
    assert circ.num_qubits==17 and circ.operation_statistics().num_toffoli_like==17
    f=km.GF2Field(6)
    data=np.arange(64,dtype=np.int64)
    xs=bit_matrix(data,6)
    ys=bit_matrix(np.asarray([f.invert(int(u)) if u else 0 for u in data],dtype=np.int64),6)
    extra=[km.q(i) for i in range(17) if km.q(i) not in [*src,*target]]
    phase=0
    for seed in range(16):
        sim=km.Simulator(batch_size=64,seed=seed,counting_operations=True)
        sim.use_same_registers_as(circ)
        sim.write_across_shots(src,xs)
        sim.do(circ)
        assert np.array_equal(sim.read_across_shots(src),xs)
        assert np.array_equal(sim.read_across_shots(target),ys)
        assert not sim.read_across_shots(extra).any()
        phase+=int(np.sum(sim.read_phase_flipped_across_shots()))
    assert bool(phase)==negative
    if not negative:
        for ext in ('kmx','kmb'):circ.to_file('receipts/fresh17r.'+ext,format=ext)
    row=dict(distinct=64,seeds=16,Q=17,T=17,negative=negative,dirty=0,value_errors=0,phase_errors=phase)
    print(row);return row

if __name__=='__main__':
    from reduced17 import schedule
    rows=[fresh(),fresh(True),run(False),run(True)]
    Path('receipts/reduced17.json').write_text(json.dumps(dict(results=rows,schedule=schedule()),indent=2))
