# SPDX-License-Identifier: Apache-2.0
"""Full input tests of the new inverse, its 12-bit lift and narrow ripple."""
import sys,json
import test_arithmetic as ta
from pathlib import Path
import numpy as np
from inverse17 import fresh17,fresh57,schedule
from ripple22 import zero24
from quantum_reciprocal import bit_matrix
import kickmix as km
import polarized_gf16_kernels as pk
import gf24_nested_norm as A
sys.path.insert(0,str(Path(__file__).resolve().parent/'stack/code'))

def checkflag():
    b=km.CircuitBuilder()
    x=b.create_quantum_register(24,'x')
    z=b.create_quantum_register(1,'z')
    zero24(b,x,z[0])
    circuit=b.finish_circuit()
    assert circuit.operation_statistics().num_toffoli_like==24 and circuit.num_qubits==46
    N=1<<17
    for start in range(0,1<<24,N):
        inputs=np.arange(start,start+N,dtype=np.int64)
        sim=km.Simulator(batch_size=N,seed=835+start,counting_operations=True)
        sim.use_same_registers_as(circuit)
        original=bit_matrix(inputs,24)
        sim.write_across_shots(x,original)
        sim.do(circuit)
        assert np.array_equal(sim.read_across_shots(z).reshape(-1),inputs==0)
        assert np.array_equal(sim.read_across_shots(x),original)
        assert not sim.read_across_shots([km.q(i) for i in range(25,46)]).any()
        assert not sim.read_phase_flipped_across_shots().any()
    return dict(name='zero24',distinct=1<<24,work=21,extra_with_flag=22,T=24,errors=0)

def terminal(dependent):
    b=km.CircuitBuilder()
    a,h,d,n=[b.create_quantum_register(12,k) for k in ('a','h','d','n')]
    if dependent:pk.dependent_opt_w3(b,a,h,d,n)
    else:pk.divide_opt_retained(b,[a,h],d)
    circuit=b.finish_circuit()
    assert circuit.num_qubits<=48+21
    f=km.GF2Field(12)
    iv=np.array([0]+[f.invert(i) for i in range(1,4096)],dtype=np.int64)
    rng=np.random.default_rng(47020)
    # Every denominator with a full additive basis of numerators, then mixed cases.
    N=4096*16
    den=np.tile(np.arange(4096,dtype=np.int64),16)
    nums=rng.integers(0,4096,(3,N),dtype=np.int64)
    for i in range(12):nums[0,i*4096:(i+1)*4096]=1<<i
    nums[:2,den==0]=0
    src=[nums[0],nums[1],den,nums[2]]
    def mul(x,y):return np.array([f.mul(int(i),int(j))for i,j in zip(x,y)],dtype=np.int64)
    q=mul(src[0],iv[den]);v=mul(src[1]^(mul(q,src[3]) if dependent else 0),iv[den])
    sim=km.Simulator(batch_size=N,seed=557,counting_operations=True)
    sim.use_same_registers_as(circuit)
    for reg,x in zip([a,h,d,n],src):sim.write_across_shots(reg,bit_matrix(x,12))
    sim.do(circuit)
    for reg,x in zip([a,h,d,n],[q,v,den,nums[2]]):assert np.array_equal(sim.read_across_shots(reg),bit_matrix(x,12))
    assert not sim.read_across_shots([km.q(i) for i in range(48,circuit.num_qubits)]).any()
    assert not sim.read_phase_flipped_across_shots().any()
    return dict(name='dependent' if dependent else 'divide',denominators=4096,shots=N,extra=circuit.num_qubits-48,T=circuit.operation_statistics().num_toffoli_like,errors=0)

def main():
    report=[ta.verify(6,fresh17,17),ta.verify(12,fresh57,57)]
    for fn in (lambda:terminal(False),lambda:terminal(True),checkflag):
        item=fn();print(item,flush=True);report.append(item)
    Path('receipts/inv17.json').write_text(json.dumps(dict(results=report,schedule=schedule()),indent=2))
if __name__=='__main__':main()

