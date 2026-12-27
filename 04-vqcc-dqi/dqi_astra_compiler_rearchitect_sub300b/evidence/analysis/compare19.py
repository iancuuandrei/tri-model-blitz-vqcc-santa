# SPDX-License-Identifier: Apache-2.0
"""Three ways to undo the same triangular pair under a 24-wire scratch limit."""
from pathlib import Path
import numpy as np
import test_arithmetic as ta
import kickmix as km
import sys,json
from collections import Counter
from kernel19 import narrow19 as inverse20
import phase6
from quantum_reciprocal import bit_matrix
sys.path.insert(0,str(Path.cwd()/'stack/code'))
import npclose
from tower_inverse import phase_product
from converter import reverse_pair
A,O=ta.A,ta.O
ta.nn.inverse_six_deferred=inverse20
def closed(b,s):
    from tower_inverse import init_norm,erase_norm,xor_product
    n=init_norm(b,s[:12],s[12:],2048)
    d=ta.nn.inverse_twelve_deferred(b,n)
    A._repay_norm_source_masks(b,s,d,2048)
    temp=b.alloc_qubits(12)
    masks=[]
    for h in (s[:12],s[12:]):
        xor_product(b,h,n,temp)
        b.swap(h,temp)
        m=b.alloc_bits(12)
        b.hmr(temp,m)
        masks.append(m)
    b.free(temp)
    phase6.phase(b,n,[(s[:12],masks[0],1),(s[12:],masks[1],1)],ta.nn)
    for m in masks:b.free(m)
    b.cx(s[12:],s[:12])
    erase_norm(b,s[:12],s[12:],n,2048)
    b.free(n)
def build(method):
    b=km.CircuitBuilder()
    b.set_max_qubits(120)
    s,a,u,v=[b.create_quantum_register(24,k) for k in ('s','a','u','v')]
    rv=A.emit_prefix(b,s,v)
    A.product(b,a,u,v)
    ru=A.emit_prefix(b,s,u)
    if method=='joint':
        reverse_pair(b,O,s,a,u,v,(rv,ru),Counter())
    elif method=='two_closings':
        npclose.emit_closing(A,b,s,u,ru)
        A.product(b,a,u,v)
        npclose.emit_closing(A,b,s,v,rv)
    elif method=='flip_source':
        z=A.inverse_deferred(b,s)
        qu=A.emit_prefix(b,s,u)
        A.product(b,a,u,v)
        qv=A.emit_prefix(b,s,v)
        closed(b,s)
        A.repay_source_masks(b,s,z)
        for w,h,r in [(u,qu,ru),(v,qv,rv)]:
            phase_product(b,s,w,h.old_target_mask,A.tensor24(2048))
            A.free_product_mask(b,h)
            A.repay_product_input(b,w,r)
    else:raise ValueError(method)
    c=b.finish_circuit()
    assert c.num_qubits<=120
    return c,km.array([*s,*a,*u,*v])
def check(method):
    c,w=build(method)
    n=8192
    gate_shots=0
    for seed in range(3):
        rng=np.random.default_rng(945103+seed)
        vals=rng.integers(0,1<<24,(4,n))
        vals[0]=np.maximum(vals[0],1)
        vals[0,:24]=1<<np.arange(24)
        vals[1:,24:40]=0
        ins=np.concatenate([bit_matrix(x,24)for x in vals])
        sim=km.Simulator(batch_size=n,seed=seed,counting_operations=True)
        sim.use_same_registers_as(c)
        sim.write_across_shots(w,ins)
        sim.do(c)
        assert np.array_equal(sim.read_across_shots(w),ins)
        assert not sim.read_across_shots([km.q(i) for i in range(96,c.num_qubits)]).any()
        assert not sim.read_phase_flipped_across_shots().any()
        counts=dict(sim.operation_statistics())
        gate_shots+=sum(counts.get(k,0)for k in ('CCX','CCZ','CSWAP'))
    row=dict(method=method,forward=297,reverse_static=c.operation_statistics().num_toffoli_like-297,
        reverse_charged=gate_shots/(n*3)-297,shots=3*n,helpers=c.num_qubits-96,errors=0)
    print(row,flush=True)
    return row
if __name__=='__main__':
    data=[check(m)for m in ('joint','two_closings','flip_source')]
    Path('../receipts/jet-alternatives-19.json').write_text(json.dumps(data,indent=2))
