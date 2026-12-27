# SPDX-License-Identifier: Apache-2.0
"""Independent recurrence oracle on the active chart order and random dirty targets."""
import test_arithmetic as ta
import numpy as np
from types import SimpleNamespace
import sys,json
import kickmix as km
from pathlib import Path
from quantum_reciprocal import bit_matrix
from tower_inverse import rows_from_columns,apply_inplace_linear,xor_product,erase_product
from monic_forney import add_scaled
import raw_query_extractor as rq
from extract_factor_order import order
from hoist5 import carry2,hoist_block5

f=km.GF2Field(12)
ordr=order()
def kap(j):
    x=2*ordr[j];return 2048^x^f.mul(x,x)
def root(x):return f.pow(x,2048) if x else 0
A=ta.A
sys.modules['confluent_ext']=SimpleNamespace(F=f,_kappa=kap,_alpha=lambda i:4096^(2*ordr[i]),_sqrt=root,_kmul=A.mul24,HOIST_NODES=tuple(range(3,17)))
def rows(fn):return rows_from_columns([fn(1<<j) for j in range(12)])
def build():
    b=km.CircuitBuilder()
    b.set_max_qubits(888)
    words=[b.create_quantum_register(24,'w'+str(i)) for i in range(33)]
    lo,hi=[b.create_quantum_register(12,name) for name in ('lo','hi')]
    dirty=b.create_quantum_register(24,'other')
    carry=b.create_quantum_register(24,'carry')
    ex=SimpleNamespace(A=A,b=b,RQ=rq,xp=xor_product,lin=apply_inplace_linear,add_scaled=add_scaled,
        erase_product=erase_product,_pa_coeff=(1470,rows(lambda x:f.mul(1470,x)),rows(lambda x:f.mul(f.invert(1470),x))),
        _pa_raw=(lo,hi),sqrt12=lambda w:apply_inplace_linear(b,w,rows(root)),sq12=lambda w:apply_inplace_linear(b,w,rows(lambda x:f.mul(x,x))))
    carry2(ex,words,carry,False);hoist_block5(ex,words,carry,False);carry2(ex,words,carry,True)
    return b.finish_circuit(),words,lo,hi,dirty,carry
def main():
    c,words,lo,hi,dirty,carry=build()
    rng=np.random.default_rng(864463)
    size=4096
    inputs=rng.integers(1<<24,size=(33,size),dtype=np.int64)
    inputs[:,:3]=np.array([0,(1<<24)-1,4096])
    u,v=rng.integers(4096,size=(2,size),dtype=np.int64)
    spectator=rng.integers(1<<24,size=size,dtype=np.int64)
    log=np.zeros(4096,dtype=np.int64);exp=np.empty(8191,dtype=np.int64)
    z=1
    for i in range(4095):
        log[z]=i;exp[i]=exp[i+4095]=z;z=f.mul(z,2)
    assert z==1
    def m(x,y):return np.where((x!=0)&(y!=0),exp[log[x]+log[y]],0)
    def mul(x,y):
        a,b=x&4095,x>>12;g,h=y&4095,y>>12
        ac=m(a,g)
        return ac^m(2048,m(b,h))^((m(a^b,g^h)^ac)<<12)
    def invk(x):
        a,b=x&4095,x>>12
        n=m(a,a)^m(a,b)^m(2048,m(b,b))
        t=np.where(n!=0,exp[4095-log[n]],0)
        return m(a^b,t)^(m(b,t)<<12)
    sq=np.array([root(i) for i in range(4096)],dtype=np.int64)
    def eval_head(h,z):return (h&4095)^mul(h>>12,z)
    def radical(h,z,j):return sq[h&4095]^mul(sq[h>>12],z^root(kap(j)))
    def direct(z,Y,advance):
        n=Y;d=1;e=0
        for i,j in enumerate((0,1,1,2)):
            q=mul(z,z)^z^kap(j)
            coef=radical(inputs[i],z,j) if i in (0,2) else sq[inputs[i]>>12]
            e^=mul(n,coef)
            if i in (0,2):e=mul(e,invk(q))
            if i<3 or advance:n,d=mul(d^mul(n,eval_head(inputs[i],z)),invk(q)),n
        return n,d,e
    z2=4096^(ordr[2]*2)
    source=inputs[3].copy()
    n,d,_=direct(z2,source,False)
    valid=n!=0
    inputs[3]=mul(d,invk(n))
    inputs[3]^=m(inputs[3]>>12,2*ordr[2])
    p,a,g,t=[eval_head(v,z2) for v in inputs[:4]]
    q0=kap(0)^kap(2);q1=kap(1)^kap(2)
    r=mul(q0^mul(p,a),q1^mul(g,t))^mul(q1,mul(p,t))
    assert np.array_equal(r[valid],invk(n)[valid])
    # Deliberately use independent PA2 on the remaining half for the dirty oracle.
    inputs[3,size//2:]=rng.integers(1<<24,size=size//2)
    t=eval_head(inputs[3],z2)
    r=mul(q0^mul(p,a),q1^mul(g,t))^mul(q1,mul(p,t))
    want=inputs.copy()
    for j in range(3,17):
        z=4096^(ordr[j]*2)
        _,_,e=direct(z,inputs[2*j-1],True)
        want[2*j]^=mul(mul(e,kap(j)^kap(0)),kap(j)^kap(1))
    # Evaluate the terminal at zero by its independent suffix products.
    pif=1
    for i in range(2,17):pif=f.mul(pif,f.invert(kap(i)))
    _,_,term=direct(0,u,True)
    term=m(term,pif)
    for seed in range(3):
        sim=km.Simulator(batch_size=size,seed=seed,counting_operations=True);sim.use_same_registers_as(c)
        for reg,w,src in [*((w,24,k) for w,k in zip(words,inputs)),(lo,12,u),(hi,12,v),(dirty,24,spectator),(carry,24,r)]:
            sim.write_across_shots(reg,bit_matrix(src,w))
        sim.do(c)
        for i,(reg,w,dst) in enumerate([*((w,24,k)for w,k in zip(words,want)),(lo,12,u),(hi,12,v^term),(dirty,24,spectator),(carry,24,r)]):
            miss=np.flatnonzero(np.any(sim.read_across_shots(reg)^bit_matrix(dst,w),axis=0))
            assert not len(miss),(i,len(miss),miss[:10])
        assert not sim.read_across_shots([km.q(i) for i in range(864,c.num_qubits)]).any()
        assert not sim.read_phase_flipped_across_shots().any()
    rep=dict(rows=size,locations=14,seeds=3,live=864,peak=c.num_qubits,T=c.operation_statistics().num_toffoli_like,
       compared_carry_identities=int(valid.sum()),errors=0)
    assert rep['T']==2652 and rep['peak']==888
    Path('receipts/hoist5.json').write_text(json.dumps(rep,indent=2))
    print(rep)
if __name__=='__main__':main()

