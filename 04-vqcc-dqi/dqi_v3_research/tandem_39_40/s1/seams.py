# SPDX-License-Identifier: Apache-2.0
"""Exercise only selected #76 extraction arithmetic, plus the proposed payment.
Apache-2.0 reference functions are evaluated in isolated namespaces in memory.
"""
from pathlib import Path
from types import SimpleNamespace as Bag
from functools import cache
import json, random, sys
from isolated import (F, Gates, ft, tw, s1, base, g24, defs, module, raw, root, digests,
                      xor, km, Q, C)
from trace_pair import measured_phase, bitview
import kernel19, lift64, extract_factor_order as ef

def attrs(m,keys):
    return {k:getattr(m,k) for k in keys.split()}

@cache
def setup():
    sched=ef.order()
    assert len(set(sched))==17 and sched[:3]==(0,1,2)
    charts={}
    for i in range(7,17):
        count,(u,w)=ef.select(sched[i],sched[2:i])
        charts[i]=dict(c=[u,w],t=[u^1,w],fully_split=count)
    ce=defs('stack/code/confluent_ext','_sqrt _kappa _kmul _ksqrt _ksquare',alias='confluent_ext',DELTA=2048,F=F)
    fix='stack/fixed_input/runs/20261119T020200Z-return-payments/'
    common=defs(fix+'aligned_native','pack un pull')
    pack,un=common.pack,common.un
    jf=Bag(sqrt=ce._sqrt,ksqrt=lambda v:un(ce._ksqrt(pack(v))),
           kmul=lambda x,y:un(ce._kmul(pack(x),pack(y))))
    m=Bag(inv=F.invert,div=lambda x,y:F.mul(x,F.invert(y)))
    end=defs(fix+'rank_one_endpoint','chart endpoint_terms',alias='rank_one_endpoint',data=lambda:charts,
             F=jf,M=m,pack=pack,un=un,pull=common.pull,kap=lambda j:ce._kappa(sched[j]),
             plus=lambda a,b:un(pack(a)^pack(b)),cj=lambda a:(a[0]^a[1],a[1]),
             sc=lambda x,s:un(ce._kmul(pack(x),s)))
    cf=defs(fix+'carry_flip','forward reverse',alias='carry_flip',
            ReciprocalHeads=lambda x,y,z:Bag(old_source=x,old_first=y,old_second=z),phase_payment=None)
    keys='init_norm erase_norm phase_product phase_linear norm_columns quadratic_basis kernel xor_product'
    nn=defs('nested_norm_inverse','inverse_twelve_deferred',alias='narrow12',
            inverse_six_deferred=kernel19.narrow19,repay_norm_entry=sys.modules['nested_norm_inverse'].repay_norm_entry,
            apply_inplace_linear=tw.apply_inplace_linear,**attrs(tw,keys))
    def dispatch(b,x):
        spare=889-b.num_allocated_qubits
        assert spare in (12,13)
        return lift64.inverse12(b,x) if spare==13 else nn.inverse_twelve_deferred(b,x)
    def step(b,x,y,z,delta,tensor):
        assert delta==2048
        ft.accumulate_product(b,x,y,z,tensor)
    def invrec(i,q,m):
        return Bag(builder_id=i,source=q,old_source_masks=m,closed=False)
    A=defs('gf24_nested_norm','mul24 inverse24 _classical_word _repay_norm_source_masks inverse_deferred source_mask free_source_masks repay_source_masks make_record emit_prefix free_product_mask repay_product_input',
           DEFAULT_DELTA=2048,FIELD=F,Prior=Bag(inverse_twelve_deferred=dispatch),InverseRecord=invrec,
           xor_linear=xor,Record=lambda i,d,m,t,g:Bag(builder_id=i,delta=d,old_target_mask=m,tensor=t,guarded=g,closed=False),
           tensor24=lambda d:base.multiplication_tensor(),product=step,**attrs(tw,keys))
    S=defs('s1_dual','dual tensor plan chart_norm forward',
           base=base,F=F,mul=F.mul,MASK=4095,DELTA=2048,rows_from_columns=tw.rows_from_columns,
           invert_binary_columns=ft.invert_binary_columns,change=tw.apply_inplace_linear,
           accumulate_product=ft.accumulate_product,xor_linear=xor,**attrs(tw,keys))
    return A,S,cf,end,ce,sched,charts

def paired(node,dirty=True,seed=8234,shots=256):
    assert 3<=node<=15
    A,S,cf,end,ce,sched,charts=setup()
    O=Bag(A=A)
    b=Gates(shots,seed+node)
    rng=random.Random(3017+node)
    def data(w):
        ret=b.alloc_qubits(w)
        b.put(ret,[rng.getrandbits(w) for i in range(shots)])
        return ret
    u=data(24)
    w=[data(24) for i in range(4)]
    d,e=w[:2]
    donor=data(12)
    z=[1,4095,4096,4097,0xffffff,0xace00a,2,8192]
    vals=(z+[rng.randrange(1,1<<24) for i in range(shots-len(z))])
    b.put(u,vals)
    expected=[b.data(t) for t in w]
    pad=data(864-b.num_allocated_qubits)
    orig={q:q.v for q in b.live}
    assert b.num_allocated_qubits==864
    aligned=node>=7
    if aligned:
        tok,empty=S.forward(O,b,u,d,e,node)
    else:
        tok,empty=cf.forward(O,b,u,d,e)
    nxt=[A.emit_prefix(b,u,t) for t in w[2:]]
    inv=[ce._kmul(s^(s>>12),F.pow(ce._kmul(s,s^(s>>12)),4094)) for s in vals]
    assert b.data(u)==inv
    if aligned:
        r=charts[node]['c']
        c=r[0]|(r[1]<<12)
        for i,s in enumerate(vals):
            x=ce._ksqrt(ce._kmul(s,expected[0][i]))
            expected[1][i]^=ce._kmul(c,x)^x^(x>>12)
    assert all(b.data(t)==[ce._kmul(s,v) for s,v in zip(inv,vec)] for t,vec in zip(w,expected))
    T_forward=b.T
    flag=b.alloc_qubits(1) if node>=9 else []
    if flag:b.put(flag,[i&1 for i in range(shots)])
    flag_before=bitview(flag)
    counts={}
    def settle(b,u,pairs,constant,scalar=None,chart=None):
        mark=b.T
        b.peak=b.num_allocated_qubits
        measured_phase(b,u,pairs,constant,scalar,borrow=donor if dirty else None)
        counts['phase']=b.T-mark
        if chart is not None:
            ft.accumulate_product(b,u,pairs[0][0],pairs[1][0],end.endpoint_terms(chart,False))
        counts['phase_plus_exit']=b.T-mark
        counts['peak_payment']=b.peak
    A.phase_affine_quotient=S.finish=settle
    cf.reverse(O,b,u,[(d,tok),(e,empty)],w[2:],nxt,chart=node if aligned else None)
    assert bitview(flag)==flag_before and not b.phase
    assert b.live==set(orig)|set(flag) and not b.classical
    assert all(q.v==v for q,v in orig.items())
    T_return=b.T-T_forward
    assert counts['phase']==(335 if dirty else 158)
    assert counts['phase_plus_exit']==counts['phase']+84*aligned
    assert counts['peak_payment']==864+(node>=9)+(24 if dirty else 45)
    assert T_return==(190 if node>=9 else 189)+4*99+counts['phase_plus_exit']
    assert T_forward==189+4*99+(99-42)*aligned
    return dict(node=node,public_label=int(sched[node]),dirty=dirty,T_forward=T_forward,T_return=T_return,
                shots=shots,HMR=b.hmr_count,phase_errors=0,restoration_errors=0,**counts)
def main():
    A,S,cf,end,ce,sched,charts=setup()
    print('order',sched)
    rows=[]
    for node in [3,7,9,15]:
        for dirty in (False,True):
            row=paired(node,dirty)
            print(row,flush=True)
            rows.append(row)
    for name in ['lift64','chart63','extract_factor_order','order11']:
        raw(name)
    Path('seams.json').write_text(json.dumps(dict(order=sched,charts=charts,source_sha256=digests,tests=rows),indent=2)+'\n')
if __name__=='__main__':main()

