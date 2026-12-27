# SPDX-License-Identifier: Apache-2.0
"""Independent, fixed-support-weight functional test. No score, no competition sampler."""
from pathlib import Path
import numpy as np
import kickmix as km
import sys,time,json
from provision import sha
def bits(x):return ((x[:,:,None]>>np.arange(12))&1).astype(bool).transpose(1,2,0).reshape(-1,len(x))
def run(path,cycles):
    p=Path(path);digest=sha(p)
    c=km.Circuit.from_file(str(p),format='kmb')
    print(digest,len(c),c.num_qubits,km.__file__,flush=True)
    regs=c.register_data
    S=km.array([q for i in range(70) for q in regs[f'S{i}']])
    E=km.array([q for i in range(4095) for q in regs[f'E{i}']])
    anc=km.array([km.q(i) for i in range(c.num_qubits) if km.q(i) not in set(S)])
    F=km.GF2Field(12)
    logs=np.zeros(4096,dtype=np.int64)
    exp=np.empty(4095,dtype=np.int64)
    x=1
    for i in range(4095):
        exp[i]=x;logs[x]=i;x=F.mul(x,F.primitive_element)
    assert x==1 and len(set(exp))==4095
    rng=np.random.default_rng(20261226671)
    table=[];start=time.time()
    for cycle in range(cycles):
        n=256
        mbuc=rng.integers(4096,size=(n,4095))
        s=np.empty((n,70),dtype=np.int64)
        ph=np.zeros(n,dtype=bool)
        weights=18+(cycle*n+np.arange(n))%18
        for i,k in enumerate(weights):
            pos=rng.choice(4095,int(k),replace=False);vals=rng.integers(1,4096,size=int(k))
            coeff=exp[(logs[vals]+np.arange(1,71)[:,None]*pos)%4095]
            s[i,:]=np.bitwise_xor.reduce(coeff,axis=1)
            ph[i]=bool(int(np.bitwise_xor.reduce(vals&mbuc[i,pos])).bit_count()&1)
        sim=km.Simulator(batch_size=n,seed=901+cycle,counting_operations=True)
        sim.use_same_registers_as(c)
        expected=bits(s);sim.write_across_shots(S,expected);sim.write_across_shots(E,bits(mbuc))
        sim.do(c)
        value_err=(sim.read_across_shots(S)^expected).any(axis=0)|sim.read_across_shots(anc).any(axis=0)
        phase_err=(sim.read_phase_flipped_across_shots()^ph)&~value_err
        row=dict(batch=cycle,n=n,value=np.where(value_err)[0].tolist(),phase=np.where(phase_err)[0].tolist(),T=float(sim.operation_statistics().num_toffoli_like/n))
        table.append(row);print(row,round(time.time()-start,1),flush=True)
        (Path('receipts')/'weight_smoke.json').write_text(json.dumps(dict(digest=digest,tier='independent fixed-weight test, not a verifier',builder_module=km.__file__,shots=len(table)*n,weights='18 through 35 in round-robin order',table=table),indent=2))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
