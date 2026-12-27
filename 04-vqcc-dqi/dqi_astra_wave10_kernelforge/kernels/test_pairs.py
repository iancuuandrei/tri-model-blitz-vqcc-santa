# SPDX-License-Identifier: Apache-2.0
"""All 2^24 inputs of the retained scalar and coupled products in native Kickmix."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import kickmix as km
from seeds import mul
root=Path(__file__).resolve().parents[1]
folder=root/'kernels/verified'
folder.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'folded'))
import test_arithmetic
from field_tensor import accumulate_product
def planes(x,n):
    return ((x[None,:]>>np.arange(n,dtype=np.uint32)[:,None])&1).astype(bool)
def run(wr):
    title='wronskian' if wr else 'mul12'
    seed='wr0' if wr else 'toom_base'
    terms=[tuple(map(int,l.split())) for l in (root/f'kernels/seeds/{seed}.dat').read_text().splitlines()]
    b=km.CircuitBuilder()
    a=b.create_quantum_register(12,'x');c=b.create_quantum_register(12,'y')
    z=b.create_quantum_register(24 if wr else 12,'target')
    accumulate_product(b,a,c,z,terms)
    original=b.finish_circuit()
    path=folder/(title+'.kmb')
    original.to_file(str(path),format='kmb')
    original.to_file(str(path.with_suffix('.kmx')),format='kmx')
    circ=km.Circuit.from_file(str(path),format='kmb')
    assert circ.num_qubits==24+len(z)
    assert circ.operation_statistics().num_toffoli_like==len(terms)
    value=1;exp=[]
    for i in range(4095):exp.append(value);value=mul(value,2)
    assert value==1 and len(set(exp))==4095
    log=np.zeros(4096,dtype=np.uint32);log[exp]=np.arange(4095,dtype=np.uint32)
    exp=np.tile(np.asarray(exp,dtype=np.uint32),3)
    batch=32768
    q=km.array([*a,*c,*z])
    rng=np.random.default_rng(12863)
    for start in range(0,1<<24,batch):
        s=np.arange(start,start+batch,dtype=np.uint32)
        x=s>>12;y=s&4095
        yy=exp[log[x]+log[y]]
        if wr:yy|=exp[log[x]+2*log[y]]<<12
        yy[(x==0)|(y==0)]=0
        acc=rng.integers(1<<len(z),size=len(x),dtype=np.uint32)
        sent=np.concatenate([planes(x,12),planes(y,12),planes(acc,len(z))])
        sim=km.Simulator(batch_size=batch,seed=1)
        sim.use_same_registers_as(circ)
        sim.write_across_shots(q,sent);sim.do(circ)
        result=sim.read_across_shots(q)
        assert np.array_equal(sent[:24],result[:24])
        assert np.array_equal(planes(yy^acc,len(z)),result[24:])
        assert not sim.read_phase_flipped_across_shots().any()
    row=dict(kernel=title,T=len(terms),qubits=circ.num_qubits,work=0,distinct=1<<24,value_errors=0,phase_errors=0,inputs_changed=0,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(row,flush=True)
    return row
if __name__=='__main__':
    (root/'receipts/pairs.json').write_text(json.dumps([run(True),run(False)],indent=2)+'\n')