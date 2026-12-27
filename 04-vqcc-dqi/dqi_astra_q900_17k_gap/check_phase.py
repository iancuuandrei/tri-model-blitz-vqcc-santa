# SPDX-License-Identifier: Apache-2.0
import test_arithmetic as ta
import phase_lift as lift
import kickmix as km
import numpy as np
from tower_inverse import erase_norm
from quantum_reciprocal import bit_matrix
import json
def check(k):
    b=km.CircuitBuilder()
    u=b.create_quantum_register(24,'u')
    z=b.create_quantum_register(12,'z')
    pairs=[(b.create_quantum_register(24,'t'+str(i)),b.create_classical_register(24,'m'+str(i)))for i in range(k)]
    norm=lift.norm_paid(b,u,pairs,2048)
    lift.emit(b,u,z,pairs)
    erase_norm(b,u[:12],u[12:],norm,2048);b.free(norm)
    c=b.finish_circuit()
    assert c.operation_statistics().num_toffoli_like==112
    rng=np.random.default_rng(945102+k)
    trials=4096
    syn=km.array([*u,*z,*(q for w,m in pairs for q in w)])
    for seed in range(2):
        sim=km.Simulator(batch_size=trials,seed=seed,counting_operations=True)
        sim.use_same_registers_as(c)
        def rnd(deg):return rng.integers(1<<deg,size=trials,dtype=np.int64)
        a=rnd(24);g=rnd(12)
        a[:24]=1<<np.arange(24)
        g[24:36]=1<<np.arange(12)
        a[36:38]=0;g[38:40]=0
        sim.write_across_shots(u,bit_matrix(a,24))
        sim.write_across_shots(z,bit_matrix(g,12))
        ph=np.zeros(trials,dtype=bool)
        for t,m in pairs:
            y=rnd(24);h=rnd(24)
            sim.write_across_shots(t,bit_matrix(y,24))
            sim.write_across_shots(m,bit_matrix(h,24))
            for j,(s,v,w,r) in enumerate(zip(a,g,y,h)):
                r0=ta.A.mul24(int(s^(s>>12)),int(v))
                ph[j]^=bool((ta.A.mul24(r0,int(w))&int(r)).bit_count()&1)
        inp=sim.read_across_shots(syn).copy()
        sim.do(c)
        assert np.array_equal(inp,sim.read_across_shots(syn))
        assert not sim.read_across_shots([km.q(i) for i in range(c.num_qubits) if km.q(i) not in syn]).any()
        assert np.array_equal(sim.read_phase_flipped_across_shots(),ph)
    return dict(pairs=k,shots=trials*2,errors=0,Q=c.num_qubits,static_T=112,before=126,ops=len(c))
if __name__=='__main__':
    data=[]
    for k in (1,2,3,4):
        data.append(check(k))
        print(data[-1],flush=True)
    (ta.root/'receipts/phase_lift.json').write_text(json.dumps(data,indent=2))
