# SPDX-License-Identifier: Apache-2.0
"""Exercise the coupled scalar updates on dirty targets with official Kickmix."""
import json, sys, os
from pathlib import Path
import numpy as np
import kickmix as km
from dqi.verify_submission_dqi import to_bits
from coupled import pair, decompose
import instrumentation as trace
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'fusion/conf_build/dqi_source/src/controller_work/work/round2/milestone152/source'))
assert len(trace.toom12())==42
f=km.GF2Field(12)
b=km.CircuitBuilder()
a=[b.create_quantum_register(12,f'A{i}') for i in range(18)]
h=b.create_quantum_register(12,'H')
q=b.create_quantum_register(12,'Q')
u=[b.create_quantum_register(12,f'U{i}') for i in range(17)]
s=[b.create_quantum_register(12,f'S{i}') for i in range(17)]
from neon_kernels import pair70_multi_scalar, gf4096_lift_data
pair70_multi_scalar(b,h,q,list(zip(a[:-1],u,s,strict=True)))
c=b.finish_circuit()
assert c.num_qubits==54*12 and c.operation_statistics().num_toffoli_like==1218
w=km.array([v for word in a+[h,q]+u+s for v in word])
rng=np.random.default_rng(11639)
for batch in range(16):
    x=rng.integers(0,4096,size=(256,54),dtype=np.int64)
    x[:,18]=np.arange(256)+batch*256
    x[:,19]=4095-x[:,18]
    y=x.copy()
    for i in range(17):
        for src,target in [(18,20+i),(19,37+i)]:
            y[:,target]^=np.array([f.mul(int(l),int(r)) for l,r in zip(x[:,i],x[:,src])])
    sim=km.Simulator(batch_size=256,counting_operations=True,seed=7742+batch)
    sim.use_same_registers_as(c)
    sim.write_across_shots(w,to_bits(x,12))
    sim.do(c)
    assert np.array_equal(sim.read_across_shots(w),to_bits(y,12))
    assert not sim.read_phase_flipped_across_shots().any()
    sim.do(c)
    assert np.array_equal(sim.read_across_shots(w),to_bits(x,12))
    assert not sim.read_phase_flipped_across_shots().any()
receipt=dict(engine=km.__file__,field=f.modulus,formula='neon pair70 with cancel28',raw_rank=gf4096_lift_data()['raw_rank'],dirty_roundtrips=4096,
             peak=c.num_qubits,helpers=0,static=c.operation_statistics().num_toffoli_like,original=2*17*42,delta_each=1218-2*17*42)
(root/'pair_test.json').write_text(json.dumps(receipt,indent=2))
print({k:v for k,v in receipt.items() if k!='terms'})
