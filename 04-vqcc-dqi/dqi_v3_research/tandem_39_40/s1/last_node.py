# SPDX-License-Identifier: Apache-2.0
"""Isolated scalar mask path through the #76 nonflip two-target boundary."""
from collections import Counter
import json, random
from pathlib import Path
from seams import Bag, setup, Gates, F, ft, tw, base, measured_phase, module, defs, digests, raw
import polarized_gf16_kernels as pk
import os

def run16(dirty,shots=256):
    A,S,cf,end,ce,sched,charts=setup()
    # Map the quotient provider to the arithmetic in the pinned K basis.
    module('aligned_native',make=end.chart)
    module('aligned_wronskian',F=end.F,plus=end.plus,cj=end.cj,sc=end.sc)
    module('stack_core',counts=Counter())
    def record(i,u,t,m,ad,iv,d):
        return Bag(builder_id=i,source=u,target=t,old_target_mask=m,adjoint_masks=ad,
                   inverse_norm_mask=iv,delta=d,closed=False)
    A.product=lambda b,x,y,z,d,tensor=None:ft.accumulate_product(b,x,y,z,tensor or base.multiplication_tensor())
    O=defs('direct_carry_arithmetic','_adjoint_consume _consume_halves _inverse_norm',
           A=A,Prior=A.Prior,init_norm=tw.init_norm,xor_product=tw.xor_product,DivisionRecord=record)
    O.restore_with_shared_norm=None
    ce.restore_multi=None
    rp=defs('return_pass','install',os=os,phase_product=tw.phase_product)
    rp.install(Bag(P=Bag(Arithmetic=A,DirectArithmetic=O)),ce,None,None)
    rng=random.Random(7616)
    b=Gates(shots,407616)
    def data(w):
        ret=b.alloc_qubits(w)
        b.put(ret,[rng.getrandbits(w) for i in range(shots)])
        return ret
    u,d,e,donor=data(24),data(24),data(24),data(12)
    vals=[1,4095,4096,4097,0xffffff,0xace00a,2,8192]+[rng.randrange(1,1<<24) for i in range(shots-8)]
    b.put(u,vals)
    expected=list(zip(vals,b.data(d),b.data(e)))
    data(864-b.num_allocated_qubits)
    orig={q:q.v for q in b.live}
    records=pk.divide_two_fused_chart16(O,b,u,d,e)
    T0=b.T
    assert len(pk.pair24_conj_and_chart_terms(16))==154
    assert T0==154+99+42+63+4*42
    c=charts[16]['c'];c=c[0]|(c[1]<<12)
    for (x,y,z),xx,yy,zz in zip(expected,b.data(u),b.data(d),b.data(e),strict=True):
        t=ce._ksqrt(ce._kmul(x,y))
        val=z^ce._kmul(c,t)^t^(t>>12)
        assert xx==x and ce._kmul(yy,x)==y and ce._kmul(zz,x)==val
    flag=data(1)
    orig[flag[0]]=flag[0].v
    def settle(b,u,pairs,constant,scalar,chart):
        assert constant is None and len(scalar)==12 and chart==16
        b.peak=b.num_allocated_qubits
        measured_phase(b,u,pairs,None,scalar,borrow=donor if dirty else None)
        ft.accumulate_product(b,u,pairs[0][0],pairs[1][0],end.endpoint_terms(16,False))
    S.finish=settle
    ce.restore_multi(O,b,u,[(d,records[0]),(e,records[1])],[],[],chart=16)
    assert b.live==set(orig) and not b.phase and not b.classical
    assert all(q.v==v for q,v in orig.items())
    assert b.T-T0==198+84+(335 if dirty else 158)
    assert b.peak==865+(24 if dirty else 45)
    return dict(node=16,public_label=int(sched[16]),dirty=dirty,T_forward=T0,T_return=b.T-T0,
                peak_payment=b.peak,HMR=b.hmr_count,shots=shots,phase_errors=0,restoration_errors=0)
if __name__=='__main__':
    rows=[run16(dirty) for dirty in (False,True)]
    print(rows)
    raw('polarized_gf16_kernels')
    Path('last_node.json').write_text(json.dumps(dict(tests=rows,source_sha256=digests),indent=2)+'\n')

