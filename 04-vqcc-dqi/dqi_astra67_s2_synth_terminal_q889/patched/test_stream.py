# SPDX-License-Identifier: Apache-2.0
import test_arithmetic as ta
import numpy as np
from pathlib import Path
import json
import kickmix as km
import return_pass as rp
from quantum_reciprocal import bit_matrix
from gf24_nested_norm import inverse24,mul24
class Wrap:
    def __init__(self,tight):
        self.b=km.CircuitBuilder()
        self.force_tight=tight
    def __getattr__(self,k):return getattr(self.b,k)

def test(tight,count,negative=False):
    b=Wrap(tight)
    u=b.create_quantum_register(24,'u')
    pairs=[(b.create_quantum_register(24,'t'+str(i)),b.create_classical_register(24,'m'+str(i))) for i in range(count)]
    M=b.create_classical_register(24,'M')
    K=b.create_classical_register(12,'K')
    n0=b.num_allocated_qubits
    b.set_max_qubits(n0+24+int(not tight))
    saved=rp.nn.inverse_six_deferred
    from kernel19 import narrow19 as inverse20
    rp.nn.inverse_six_deferred=inverse20
    try:
        rp.stream(b,u,pairs,M,K,negative=negative)
    finally:
        rp.nn.inverse_six_deferred=saved
    circ=b.finish_circuit()
    n=4096
    f=km.GF2Field(12)
    errors=0
    for seed in range(3):
        rng=np.random.default_rng(90741+seed)
        sim=km.Simulator(batch_size=n,seed=seed)
        sim.use_same_registers_as(circ)
        def put(word,x):
            sim.write_across_shots(word,bit_matrix(np.asarray(x,dtype=np.int64),len(word)))
        den=rng.integers(1<<24,size=n)
        if seed==0:den=np.arange(n)
        if seed==1:den[:32]=[0,1,4095,4096,4097,16777215,2,8192]*4
        put(u,den)
        inv=[inverse24(int(x)) for x in den]
        ni=[mul24(s,s^(s>>12)) for s in inv]
        assert all(x<4096 for x in ni)
        cm=rng.integers(1<<24,size=n)
        sm=rng.integers(4096,size=n)
        put(M,cm);put(K,sm)
        ph=np.array([((i&int(m)).bit_count()^(z&int(k)).bit_count())&1 for i,m,z,k in zip(inv,cm,ni,sm)],dtype=bool)
        for w,m in pairs:
            xs=rng.integers(1<<24,size=n);ms=rng.integers(1<<24,size=n)
            ms[:30]=0
            put(w,xs);put(m,ms)
            ph^=np.array([(mul24(i,int(x))&int(h)).bit_count()&1 for i,x,h in zip(inv,xs,ms)],dtype=bool)
        data=km.array([km.q(i) for i in range(circ.num_qubits)])
        before=sim.read_across_shots(data).copy()
        sim.do(circ)
        assert np.array_equal(before,sim.read_across_shots(data))
        errors+=int(np.sum(sim.read_phase_flipped_across_shots()^ph))
    st=circ.operation_statistics().num_toffoli_like
    row=dict(tight=tight,targets=count,negative=negative,shots=n*3,phase_errors=errors,value_scratch_errors=0,helpers=circ.num_qubits-n0,static_T=st,ops=len(circ))
    print(row,flush=True)
    assert bool(errors)==negative and st==218
    return row
if __name__=='__main__':
    rows=[test(True,k) for k in (1,2,3,4)]+[test(False,4),test(True,2,True)]
    Path('receipts/stream.json').write_text(json.dumps(rows,indent=2))
