# SPDX-License-Identifier: Apache-2.0
"""Full input tests, with source-copy and deferred parent interfaces."""
from pathlib import Path
import json
import test_arithmetic as ta
import numpy as np
import kickmix as km
from quantum_reciprocal import bit_matrix
from tower_inverse import quadratic_basis,apply_inplace_linear as change,init_norm,erase_norm
from inverse20 import inverse20
import nested_norm_inverse as nn
def run(parent=False,keep=False,bad=False,compact=False):
    b=km.CircuitBuilder()
    n=12 if parent else 6
    src=b.create_quantum_register(n,'x')
    if parent:
        d=quadratic_basis(12)['delta']
        word=init_norm(b,src[:6],src[6:],d)
    else:
        word=b.alloc_qubits(6)
        b.cx(src,word)
    b.set_max_qubits(n+(16 if compact else 12))
    if compact:
        from compact19 import deferred19
        assert not keep
        v=deferred19(b,word)
    else:v=inverse20(b,word,keep)
    if keep:
        masks,w=v
        change(b,word,quadratic_basis(6)['to_tower'])
        erase_norm(b,word[:3],word[3:],w,5);b.free(w)
        change(b,word,quadratic_basis(6)['from_tower'])
    else:masks=v
    if parent:
        nn.repay_norm_entry(b,src[:6],src[6:],d,masks)
    else:
        change(b,src,quadratic_basis(6)['to_tower'])
        b.cz(src[:3],masks[0])
        if not bad:b.cz(src[3:],masks[1])
        for a in masks:b.free(a)
        change(b,src,quadratic_basis(6)['from_tower'])
    c=b.finish_circuit()
    assert c.num_qubits==n+(16 if compact else 12)
    assert c.operation_statistics().num_toffoli_like==20-int(compact)+15*parent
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
    assert bool(phase)==bad
    if not bad and not keep:
        for ext in ('kmx','kmb'):
            c.to_file(str(Path('receipts')/(('parent' if parent else 'inv6')+('c' if compact else '')+'.'+ext)),format=ext)
    row=dict(compact=compact,parent=parent,keep=keep,negative=bad,distinct=len(data),seeds=8,value_errors=0,phase_errors=phase,dirty=0,T=c.operation_statistics().num_toffoli_like,Q=c.num_qubits)
    print(row,flush=True)
    return row
if __name__=='__main__':
    rows=[run(i,j) for i in (False,True) for j in (False,True)]+[run(parent=i,compact=True) for i in (False,True)]+[run(bad=True)]
    Path('receipts/inv6.json').write_text(json.dumps(rows,indent=2)+'\n')