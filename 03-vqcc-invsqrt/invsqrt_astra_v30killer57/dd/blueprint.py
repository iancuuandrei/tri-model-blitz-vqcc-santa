# SPDX-License-Identifier: Apache-2.0
"""Test the dossier's numerical hypotheses separately from the emitted arithmetic."""
from arithmetic import *
from angles import lp
from core import K,NW,Tape,ONE,row
from pathlib import Path
import math

def carry_test(m,bank):
    # All sign / variable divisor / target words for a full row.
    c=Tape(29+m)
    c.tag('ROW')
    span=m+3
    target=list(range(span))
    v=list(range(span,span+m))
    sign=span+m
    c.alloc(c.cap-22-2)
    c.extra=list(range(22,22+bank-2))
    row(c,sign,[ONE]+v+[ONE],target)
    f=c.ops;rev=c.rev(f)
    N=1<<(span+m+1)
    s=K.Sim(N,c.cap,seed=237)
    a=np.arange(N,dtype=np.int64)
    s.set_word(target+v+[sign],a);orig=s.q.copy()
    d=(1<<(m+1))+1+2*((a>>span)&((1<<m)-1))
    exp=(a+(2*(a>>(span+m))-1)*d)&((1<<span)-1)
    s.run(f)
    assert np.array_equal(s.get_word(target),exp)
    s.run(rev)
    assert np.array_equal(s.q,orig) and not s.sign.any()
    static=sum(t[0] in ('CCX','ANDC','CANDC','CSWAP','CCZ') for t in rev)
    return dict(variable_bits=m,clean_bank=bank,rows=N,forward=c.toffolis_exp(f),reverse=c.toffolis_exp(rev),
        reverse_static=static,schedule=NW.plan(m,bank)[0],restored=True,roundtrip_sampled_sign_errors=0)

def conflicts(q,u,y,m):
    v=q-(1<<m);d=2*q+1
    r=(1<<27)+u
    for j in range(25,18,-1):
        r-=np.where(r<0,-1,1)*(d<<(j-m))
    assert np.all((r<0)==(1-(y>>19&1)))
    out={}
    for i in [21,20]:
        digit=(y>>i)&1
        key=2*v+(y>>19&1)
        for t in range(6):
            states=np.zeros(1<<(m+1+t),np.int8)
            np.bitwise_or.at(states,key,(1<<digit).astype(np.int8))
            bad=np.flatnonzero(states==3)
            doc={'conflicting_keys':len(bad)}
            if len(bad):
                b=key==bad[0]
                doc['first_witness']=[dict(x=int(a+1),v=int(v[a]),y6=int(y[a]>>21&1),y7=int(y[a]>>20&1),
                                        y8=int(y[a]>>19&1),residue=int(r[a])) for a in [np.flatnonzero(b&(digit==k))[0] for k in (0,1)]]
            out[f'y{27-i}_using_v_y8_and_{t}_more_bits']=doc
            if len(bad)==0:break
            key=key*2+(r>>(20-t)&1)
    return out

def diagnose(m):
    x=np.arange(1,N+1)
    k,d,a,p=front(x,m,wrap=False)
    pp=np.unique(p)
    out=dict(m=m,inputs=N,probe_counts=[],D1_min_x=int(a.argmin()+1),P_min_x=int(p.argmin()+1),
             D1_too_wide=int(np.sum((a<-(1<<(24-m)))|(a>=1<<(24-m)))),
             P_over_claim_520224=int(np.sum(np.abs(p)>520224)))
    for cut in (2,3,4,5):
        h,pairs,neg=pair_table(m,cut)
        u=2*p+h[p]
        mapping=2*pp+h[pp]
        o=dict(cut=cut,pairs=pairs,negative_bias_max=neg,distinct_p=len(pp),
               collisions=len(pp)-len(np.unique(mapping)),high_overflow_inputs=int(np.sum(u>=1<<(26-m))))
        out['probe_counts'].append(o)
        if cut!=4:continue
        y,_=main(d,m,u,wrap=False)
        out['retirement']=conflicts(d>>1,u,y,m)
        y2,_=main(d,m,u,wrap=True)
        z=np.flatnonzero(y!=y2)
        out.update(changed_y_after_wrap=len(z),example_x=[int(i)+1 for i in z[:10]],
                   max_y_change=int(np.max(np.abs(y-y2))))
        # This is an optimistic diagnostic with exact arithmetic even outside the signed U range.
        target,tol=reference(x)
        w=y2<<k
        for bits in (32,33):
            fit=lp(w if bits==33 else (w+1)&~1,target,tol,bits)
            out['wrapped_fit'+str(bits)]={k:fit[k] for k in ('bound','margin','worst_x','ratio')}
    return out

if __name__=='__main__':
    Path('evidence').mkdir(exist_ok=True)
    data={'carry_tests':[carry_test(m,b) for m in (6,7) for b in (3,4)]}
    print(data,flush=True)
    for m in (6,7):
        doc=diagnose(m)
        data[str(m)]=doc
        print(json.dumps(doc),flush=True)
        Path('evidence/blueprint.json').write_text(json.dumps(data,indent=2)+'\n')
