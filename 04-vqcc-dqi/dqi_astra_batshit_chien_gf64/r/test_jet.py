# SPDX-License-Identifier: Apache-2.0
"""Direct native test of fresh terminal and converter cell implementations."""
import json
from pathlib import Path
import numpy as np
import kickmix as km
P=Path(__file__).resolve().parent
def check(i):
    rng=np.random.default_rng(116985+i)
    n=48 if i>=0 else 24
    width=12+2*n
    reg=km.array([km.q(j) for j in range(width)])
    old,new=[km.Circuit.from_file(str(P/'jet'/(key+str(i)+'.kmb')),format='kmb') for key in ('before','after')]
    assert old.num_qubits==new.num_qubits==width+n//2
    anc=km.array([km.q(j) for j in range(width,new.num_qubits)])
    cbits=km.array([km.b(j) for j in range(old.num_bits)])
    assert old.num_bits==new.num_bits==n
    fails=dict(values=0,masks=0,phase=0,junk=0)
    shots=4096
    for seed in range(2):
        data=rng.integers(0,2,size=(width,shots),dtype=np.uint8).astype(bool)
        if seed==0:
            data[:2*n,:n*n]=False
            for j in range(n*n):
                a=j//n
                b=j%n
                data[a,j]=True
                data[n+b,j]=True
        def run(c):
            s=km.Simulator(batch_size=shots,seed=seed,counting_operations=True)
            s.use_same_registers_as(c)
            s.write_across_shots(reg,data)
            s.do(c)
            return s.read_across_shots(reg).copy(),s.read_across_shots(cbits).copy(),s.read_phase_flipped_across_shots().copy(),s.read_across_shots(anc).copy()
        a,z=run(old),run(new)
        for key,x,y in zip(fails,a,z):
            diff=(x|y) if key=='junk' else (x^y)
            fails[key]+=int((diff if diff.ndim==1 else np.any(diff,axis=0)).sum())
    assert sum(fails.values())==0,(i,fails)
    return dict(cell=i,total=2*shots,basis_pairs=n*n,errors=fails,old_T=old.operation_statistics().num_toffoli_like,new_T=new.operation_statistics().num_toffoli_like)
if __name__=='__main__':
    data=[]
    for i in range(-1,8):
        data.append(check(i))
        print(data[-1],flush=True)
    (P/'receipts/jet_tests.json').write_text(json.dumps(data,indent=2))

