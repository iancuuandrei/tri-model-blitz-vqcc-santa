# SPDX-License-Identifier: Apache-2.0
"""Stream one scaled cofactor evaluation with exactly two auxiliary field words.
The probe pays a classical output mask and reverses the polynomial recurrence.
An isolated kernel, not an in-place change of basis or an overall DQI score.
"""
import json,sys,random
from pathlib import Path
import numpy as np
import test_arithmetic as ta
import kickmix as km
from quantum_reciprocal import xor_linear,bit_matrix
from tower_inverse import apply_inplace_linear as change,rows_from_columns,phase_product
from field_tensor import accumulate_product
from instrumentation import toom12
sys.path.insert(0,str(next(Path('stack/fixed_input/runs').glob('*block-source'))))
from compact_finish import M,places,packed,project,add,scale,kmul
from functools import cache
@cache
def cols(scale):
    return [M.mul(1<<j,scale)for j in range(12)]
def ax(b,x,y,c):
    if c:xor_linear(b,x,y,cols(c))
def times(b,x,c):
    assert c
    if c!=1:change(b,x,rows_from_columns(cols(c)))
def build(x):
    b=km.CircuitBuilder()
    b.set_max_qubits(889)
    inputs=b.create_quantum_register(816,'coeff')
    spectators=b.create_quantum_register(49,'reserved')
    mu=b.create_classical_register(12,'out_mask')
    regs=[inputs[i:i+12] for i in range(0,len(inputs),12)]
    H,qt,L0,L1=regs[-4:]
    terms=toom12()
    theta=M.sqrt(x)
    s,t=b.alloc_qubits(12),b.alloc_qubits(12)
    def act(a,basis,result):
        ax(b,a[1],a[0],x)
        accumulate_product(b,a[0],basis,result,terms)
        ax(b,a[1],a[0],x)
    def step(i,e,d,undo):
        r,q,j,k=[regs[8*i+h:8*i+h+2] for h in (0,2,4,6)]
        def row():
            for word,c in ((j[0],e),(j[1],M.mul(e,x)),(k[0],M.mul(e,theta)),(k[1],M.mul(M.mul(e,theta),x))):
                ax(b,word,s,c)
        if not undo:
            times(b,s,d);act(q,t,s);row()
            times(b,t,d);act(r,s,t)
        else:
            act(r,s,t);times(b,t,M.inv(d))
            row();act(q,t,s);times(b,s,M.inv(d))
    b.cx(L0,t);ax(b,L1,t,theta)
    schedule=[];p=1
    for i in reversed(range(8)):
        d=M.peval(places[i].poly,x)
        schedule.append((i,p,d))
        step(i,p,d,False)
        p=M.mul(p,d)
    # S + (qt+sqrt(x))T + P H is the square root of the scan polynomial value.
    b.cz(s,mu)
    phase_product(b,qt,t,mu,terms)
    for word,c in ((t,theta),(H,p)):
        for i,col in enumerate(cols(c)):
            for j in range(12):
                if col>>j&1:b.cz(word[i],mu[j])
    for i,e,d in reversed(schedule):step(i,e,d,True)
    ax(b,L1,t,theta);b.cx(L0,t)
    b.free(s);b.free(t)
    c=b.finish_circuit()
    assert c.operation_statistics().num_toffoli_like==2*16*42 and c.num_qubits==889
    return c,inputs,mu
def datasets():
    rng=random.Random(652139907)
    for sample in range(256):
        a=[rng.randrange(4096)for _ in range(17)]+[rng.randrange(1,4096)]
        b=[rng.randrange(4096)for _ in range(17)]
        y=[[rng.randrange(4096)for _ in range(17)]for i in range(2)]
        t,h=rng.randrange(4096),rng.randrange(4096)
        frames,leaf=project(a,b,y)
        init=[z for _,_,r,q,_,_,_,hc in frames for arr in (r,q,*hc)for z in arr]+[h,t,*leaf]
        yield init,packed(frames,leaf,h,t)
if __name__=='__main__':
    data=list(datasets())
    vals=np.array([i for i,w in data],dtype=np.int64)
    X=np.concatenate([bit_matrix(i,12)for i in vals.T])
    rng=np.random.default_rng(94523)
    report=[]
    for x in [0,1,2,17,34,4095]:
        c,inputs,mu=build(x)
        masks=rng.integers(4096,size=len(vals))
        expected=np.array([(int(m)&M.sqrt(M.peval(w,x))).bit_count()%2 for m,(_,w) in zip(masks,data)],dtype=bool)
        sim=km.Simulator(batch_size=len(vals),seed=x+1,counting_operations=True)
        sim.use_same_registers_as(c)
        allw=km.array([km.q(i) for i in range(c.num_qubits)])
        sim.write_across_shots(inputs,X);sim.write_across_shots(mu,bit_matrix(masks,12))
        before=sim.read_across_shots(allw).copy()
        sim.do(c)
        assert np.array_equal(before,sim.read_across_shots(allw))
        assert np.array_equal(expected,sim.read_phase_flipped_across_shots())
        report.append(dict(point=x,valid=len(data),Q=c.num_qubits,T=c.operation_statistics().num_toffoli_like,ops=len(c),dirty=0,phase_errors=0))
        print(report[-1],flush=True)
    Path('../receipts/ray11.json').write_text(json.dumps(report,indent=2))
