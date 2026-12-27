# SPDX-License-Identifier: Apache-2.0
"""Independent Kickmix tests for each forward reciprocal and the terminal return."""
import sys,json
from pathlib import Path
from collections import Counter
import kickmix as km
import numpy as np
root=Path(__file__).resolve().parent
_base = 'stack' if (root/'stack/conf_build').exists() else 'fusion'
src=root/_base/'conf_build/dqi_source/src/controller_work'
sys.path[:0]=[str(src/p) for p in ('work/round2/milestone152/source','night_schedule','after_c5/arithmetic_t','night_c27/arithmetic','after_c5/extractor_width')]
from quantum_reciprocal import bit_matrix
from inverse19 import fresh19,fresh59
from neon_kernels import compact_inverse_twelve_61
from converter import reverse_pair
import gf24_nested_norm as A
import direct_carry_arithmetic as O
import nested_norm_inverse as nn
O.A=A
O.Prior=nn

def verify(n,func,cost):
    b=km.CircuitBuilder()
    x=b.create_quantum_register(n,'x')
    y=func(b,x)
    c=b.finish_circuit()
    f=km.GF2Field(n)
    inputs=np.arange(1<<n,dtype=np.int64)
    expected=bit_matrix(np.array([f.invert(int(x)) if x else 0 for x in inputs],dtype=np.int64),n)
    anc=[km.q(i) for i in range(c.num_qubits) if km.q(i) not in [*x,*y]]
    for seed in range(3):
        sim=km.Simulator(batch_size=len(inputs),seed=seed,counting_operations=True)
        sim.use_same_registers_as(c)
        sim.write_across_shots(x,bit_matrix(inputs,n))
        sim.do(c)
        assert np.array_equal(sim.read_across_shots(x),bit_matrix(inputs,n))
        assert np.array_equal(sim.read_across_shots(y),expected)
        assert not sim.read_across_shots(anc).any()
        assert not sim.read_phase_flipped_across_shots().any()
    assert c.operation_statistics().num_toffoli_like==cost
    rep=dict(name=func.__name__,Q=c.num_qubits,extra=c.num_qubits-n,T=cost,distinct=1<<n,seeds=3,value_errors=0,phase_errors=0)
    print(rep,flush=True)
    return rep

def check_pair():
    b=km.CircuitBuilder()
    s,a,u,v=[b.create_quantum_register(24,k) for k in ('s','a','u','v')]
    rv=A.emit_prefix(b,s,v)
    A.product(b,a,u,v)
    ru=A.emit_prefix(b,s,u)
    reverse_pair(b,O,s,a,u,v,(rv,ru),Counter())
    c=b.finish_circuit()
    rng=np.random.default_rng(433252)
    for seed in [2,3,7]:
        sim=km.Simulator(batch_size=16384,seed=seed,counting_operations=True)
        sim.use_same_registers_as(c)
        words=rng.integers(0,1<<24,(4,16384),dtype=np.int64)
        words[0]=np.maximum(words[0],1)
        words[0,:24]=1<<np.arange(24)
        words[1:,24:36]=0
        sig=km.array([*s,*a,*u,*v])
        ins=np.concatenate([bit_matrix(x,24) for x in words])
        sim.write_across_shots(sig,ins)
        sim.do(c)
        assert np.array_equal(ins,sim.read_across_shots(sig))
        assert not sim.read_across_shots([km.q(i) for i in range(96,c.num_qubits)]).any()
        assert not sim.read_phase_flipped_across_shots().any()
    cost=int(c.operation_statistics().num_toffoli_like)
    rep=dict(name='shared_terminal',Q=c.num_qubits,T_reverse=cost-297,shots=3*16384,value_errors=0,phase_errors=0)
    print(rep,flush=True)
    return rep

if __name__=='__main__':
    data=[verify(12,compact_inverse_twelve_61,61),check_pair(),verify(6,fresh19,19),verify(12,fresh59,59)]
    (root/'receipts/arithmetic.json').write_text(json.dumps(data,indent=2))
