# SPDX-License-Identifier: Apache-2.0
"""Isolated in-memory terminal tests. Uses no binary benchmark input."""
import sys,os,resource,json
from pathlib import Path
import numpy as np
import kickmix as km
P=Path(__file__).resolve().parent
import test_arithmetic as ta
from quantum_reciprocal import bit_matrix
import terminal67 as t
F=km.GF2Field(12)
def build(negative=False,single=False):
    b=km.CircuitBuilder()
    b.set_max_qubits(889)
    z=b.create_quantum_register(12,'z')
    ws=[b.create_quantum_register(12,f'w{i}')for i in range(4)]
    rest=b.alloc_qubits(867-60)
    data=t.invert_and_hold(b,z)
    from tower_inverse import xor_product
    for j in ((0,) if single else (0,2)):
        pairs=[]
        for w in (ws if single else ws[j:j+2]):
            tmp=b.alloc_qubits(12)
            xor_product(b,z,w,tmp)
            b.swap(w,tmp)
            m=t.measure(b,tmp);b.free(tmp)
            pairs.append((w,m))
        if negative and j==0:
            b.x(pairs[0][1][0])
        t.pay_group(b,z,data,pairs)
    t.release(b,z,data)
    assert b.num_allocated_qubits==867
    c=b.finish_circuit()
    assert c.num_qubits==889
    return c,z,ws
def run(negative=False,single=False):
    c,z,ws=build(negative,single)
    shots=65536 if not negative else 4096
    vals=np.arange(shots)%4096
    inv=np.array([F.invert(k) if k else 0 for k in range(4096)],dtype=np.int64)[vals]
    rng=np.random.default_rng(6768)
    inp=rng.integers(4096,size=(4,shots),dtype=np.int64)
    inp[:,vals==0]=0
    for i in range(shots//4096):
        sl=slice(4096*i,4096*(i+1))
        if i<12:inp[i%4,sl]=np.where(vals[sl]==0,0,1<<i)
    sim=km.Simulator(batch_size=shots,seed=670,counting_operations=True)
    sim.write_across_shots(z,bit_matrix(vals,12))
    for w,x in zip(ws,inp):sim.write_across_shots(w,bit_matrix(x,12))
    sim.do(c)
    ve=(sim.read_across_shots(z)^bit_matrix(inv,12)).any(axis=0)
    for w,x in zip(ws,inp):
        want=np.fromiter((F.mul(int(i),int(v))for i,v in zip(inv,x)),dtype=np.int64)
        ve|=(sim.read_across_shots(w)^bit_matrix(want,12)).any(axis=0)
    pe=sim.read_phase_flipped_across_shots().reshape(-1)
    se=np.zeros_like(pe)
    for lo in range(60,889,32):
        se|=sim.read_across_shots(km.array([km.q(i) for i in range(lo,min(lo+32,889))])).any(axis=0)
    report=dict(name='F4_witness' if single else 'F8_witness',negative=negative,shots=shots,q=c.num_qubits,
                static_T=c.operation_statistics().num_toffoli_like,
                charged_sum=sim.operation_statistics().num_toffoli_like,
                syndrome=int(ve.sum()),scratch=int(se.sum()),phase=int(pe.sum()))
    print(report,flush=True)
    assert not ve.any() and not se.any() and bool(pe.any())==negative
    if negative: assert np.array_equal(pe,inp[0]%2==1)
    return report

def check_zero():
    b=km.CircuitBuilder()
    b.set_max_qubits(45)
    x=b.create_quantum_register(24,'x')
    z=b.create_quantum_register(1,'z')
    t.zero20(b,x,z[0])
    c=b.finish_circuit()
    assert c.num_qubits==45 and c.operation_statistics().num_toffoli_like==25
    batch=65536
    scratch=km.array([km.q(i) for i in range(25,45)])
    for i in range(256):
        vals=np.arange(batch,dtype=np.int64)+(i<<16)
        bits=bit_matrix(vals,24)
        dirty=bit_matrix((vals>>3)^i,1)
        sim=km.Simulator(batch_size=batch,seed=67300+i)
        sim.write_across_shots(x,bits)
        sim.write_across_shots(z,dirty)
        sim.do(c)
        assert np.array_equal(sim.read_across_shots(x),bits)
        assert np.array_equal(sim.read_across_shots(z),dirty^(vals[None,:]==0))
        assert not sim.read_across_shots(scratch).any()
        assert not sim.read_phase_flipped_across_shots().any()
    return dict(name='zero20',domain=1<<24,helpers=20,static_T=25,mean_T=24,
                value_errors=0,phase_errors=0,scratch_errors=0)

def check_escrow():
    from monic_forney import add_scaled
    b=km.CircuitBuilder()
    ds=[b.create_quantum_register(12,'d'+str(i)) for i in range(3)]
    x,y=[b.create_quantum_register(24,k) for k in ('x','y')]
    flag=b.create_quantum_register(1,'flag')[0]
    t.restore_escrow(b,flag,ds,x,y)
    # Undo with the original selected map in reverse order.
    b.cswap(flag,x,y)
    b.ccx(flag,x[:12],ds[0])
    b.ccx(flag,x[12:],ds[2])
    b.ccx(flag,x,y)
    b.cx(ds[1],ds[0])
    add_scaled(b,ds[1],ds[2],2048)
    b.ccx(flag,ds[0],x[:12])
    b.ccx(flag,ds[2],x[12:])
    b.cx(ds[1],ds[0])
    add_scaled(b,ds[1],ds[2],2048)
    t.fanout(b,flag,ds[2],ds[1],ds[0])
    b.ccx(flag,ds[2],ds[1])
    change=t.change
    from tower_inverse import rows_from_columns
    for a in (2048,F.invert(2048)):
        change(b,ds[2],rows_from_columns([F.mul(a,1<<i) for i in range(12)]))
        if a==2048:b.ccx(flag,ds[2],ds[0])
    c=b.finish_circuit()
    assert c.num_qubits==85 and c.operation_statistics().num_toffoli_like==72+96+12+24
    q=km.array([km.q(i) for i in range(85)])
    data=np.zeros((85,256),dtype=bool)
    data[:84,:84]=data[:84,128:212]=np.eye(84,dtype=bool)
    data[84,128:]=True
    sim=km.Simulator(batch_size=256,seed=670)
    sim.write_across_shots(q,data)
    sim.do(c)
    assert np.array_equal(sim.read_across_shots(q),data)
    assert not sim.read_phase_flipped_across_shots().any()
    return dict(name='escrow_and_fanout',control_branches=2,basis_inputs=84,
                value_errors=0,phase_errors=0,static_T=72+12,reference_T=96+24)

if __name__=='__main__':
    data=[run(),run(single=True),run(True),check_escrow(),check_zero()]
    print(data)
    path=P/'receipts'/'terminal67.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+'\n')
