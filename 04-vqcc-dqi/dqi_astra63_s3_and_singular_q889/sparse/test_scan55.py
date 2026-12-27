# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Run the emitted controller and all 4,026 cells on actual degree <=35 evaluations."""
import sys,json
import numpy as np
from pathlib import Path
import test_arithmetic as ta
import kickmix as km
from quantum_reciprocal import bit_matrix
from dynamic55 import Shortener,W
from trace_plan import SCAN,plan,bits
from test_dynamic55 import rank

def run():
    n=len(SCAN)
    b=km.CircuitBuilder()
    # Independent input wires for evaluations, used only in this test circuit.
    d=b.create_quantum_register(n*12,'D')
    v=b.create_quantum_register(12,'V')
    m=b.create_classical_register(12*n,'M')
    acc=b.alloc_qubits(W)
    ladder=b.alloc_qubits(10)
    words=[m[12*i:12*i+12] for i in range(n)]
    ctrl=Shortener(b,words,acc)
    for i,mask in enumerate(words):
        ctrl.cell(i,d[12*i:12*i+12],v,mask,ladder)
    ctrl.finish()
    b.free(ladder);b.free(acc)
    c=b.finish_circuit()
    assert c.operation_statistics().num_toffoli_like==11*n
    e,cl,checks=plan()
    cols=[0]*n
    for i,(l,h,j,w) in enumerate(checks):
        for k in range(l,h+1):
            if k==h or e[k]>>j&1:cols[k]|=1<<i
    field=km.GF2Field(12)
    logs=np.zeros(4096,dtype=np.int64)
    exps=np.empty(8191,dtype=np.int64)
    g=1
    for j in range(4095):
        exps[j]=exps[j+4095]=g
        logs[g]=j;g=field.mul(g,2)
    assert g==1
    N=256
    X=logs[np.array(SCAN)][:,None]
    def bitplane(y):
        return ((y[:,None,:]>>np.arange(12)[None,:,None])&1).astype(bool).reshape(-1,N)
    rng=np.random.default_rng(5504)
    for seed in range(2):
        locator=rng.integers(4096,size=(36,N),dtype=np.int64)
        locator[:,:64]=0
        y=np.zeros((n,N),dtype=np.int64)
        for coeff in reversed(locator):
            y=coeff^np.where(y==0,0,exps[X+logs[y]])
        val=rng.integers(1,4096,size=N,dtype=np.int64)
        mask=rng.integers(1,4096,size=(n,N),dtype=np.int64)
        for j in range(N):
            holes=(0,n,6,7,9,24,128,255,1000,2200)[j%10]
            mask[rng.choice(n,holes,replace=False),j]=0
        expected_T=0
        for j in range(N):
            z=np.flatnonzero(mask[:,j]==0)
            expected_T+=11*(n-len(z))-255+rank(cols[i] for i in z)
        phase=np.bitwise_xor.reduce(np.where(y==0,mask&val,0),axis=0)
        want=np.array([int(t).bit_count()%2 for t in phase],dtype=bool)
        sim=km.Simulator(batch_size=N,seed=seed,counting_operations=True)
        sim.use_same_registers_as(c)
        for a,w in [(d,bitplane(y)),(m,bitplane(mask)),(v,bit_matrix(val,12))]:sim.write_across_shots(a,w)
        sim.do(c)
        for a,w in [(d,bitplane(y)),(m,bitplane(mask)),(v,bit_matrix(val,12))]:assert np.array_equal(sim.read_across_shots(a),w)
        assert not sim.read_across_shots(acc).any() and not sim.read_across_shots(ladder).any()
        assert np.array_equal(want,sim.read_phase_flipped_across_shots())
        measured=sim.operation_statistics().num_toffoli_like
        assert measured==expected_T,(measured,expected_T)
        print(seed,expected_T,flush=True)
    return dict(cells=n,seeds=2,samples=N*2,helpers=c.num_qubits-len(d)-len(v),static_T=11*n,errors=0)
if __name__=='__main__':
    data=run()
    print(data)
    Path('receipts/dynamic-km.json').write_text(json.dumps(data,indent=2)+'\n')
