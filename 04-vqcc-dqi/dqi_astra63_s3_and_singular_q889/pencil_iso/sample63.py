# SPDX-License-Identifier: Apache-2.0
"""Regenerate the 5 observed controls and their first 12 clean HMR outputs."""
import hashlib,json,numpy as np,kickmix as km
from dqi import verify_submission_dqi as v
from pathlib import Path
spec=v.ProblemSpecDQI.benchmark_instance()
w=v.optimal_dqi_weights(4095,35,12,2016)**2
F=km.GF2Field(12)
tables=v.FieldTables(F)
b=km.CircuitBuilder()
s=[b.create_quantum_register(12,f"S{i}") for i in range(70)]
e=[b.create_classical_register(12,f"E{i}") for i in range(4095)]
q=b.alloc_qubits(12)
m=b.alloc_bits(12)
b.hmr(q,m)
circ=b.finish_circuit()
rows=[]
tape=bytearray()
for r in json.loads(Path("cases63.json").read_text()):
    seed=v._initial_seed(r["origin"],r["salt"])
    bseed=np.random.SeedSequence(seed,pool_size=8).generate_state(3200,dtype=np.uint64).reshape(-1,2,4)[r['batch']]
    rng,sim_seed=[int.from_bytes(x,'little') for x in bseed]
    S,E,p=v.sample_shots(spec,tables,np.random.default_rng(rng),256,w)
    j=r["lane"]
    for a,key in ((S,"syndrome_sha256"),(E,"masks_sha256")):
        assert hashlib.sha256(a[j].astype("<u2").tobytes()).hexdigest()==r[key]
    assert p[j]==bool(r['phase'])
    sim=km.Simulator(batch_size=256,debug_print=False,counting_operations=True,seed=sim_seed)
    sim.use_same_registers_as(circ)
    sim.do(circ)
    bits=sim.read_across_shots(m)
    d=1+int(bits.reshape(12,256)[:,j].astype(np.int64)@(1<<np.arange(12)))
    shifted=[F.mul(int(x),F.pow(F.primitive_element,(i*d)%4095)) for i,x in enumerate(S[j],1)]
    tape.extend(S[j].astype("<u2").tobytes()+E[j].astype("<u2").tobytes()+bytes([int(p[j])]))
    print(r["salt"],r['batch'],j,"d",d,flush=True)
    rows.append(dict(**r,d=d,shifted=shifted))
Path("tmp/controls.json").write_text(json.dumps(rows,indent=2))

import struct
Path("tmp/hist.bin").write_bytes(struct.pack("<4sIIII",b"DQIB",256,70,4095,12)+tape+bytes(8331*(256-len(rows))))
