# SPDX-License-Identifier: Apache-2.0
"""Extra rounding probes. Run alongside the unpacked source to regenerate these diagnostics."""
from oracle import *
from angles import lp
from router import observable
from pathlib import Path
from predict import domain
from polynomial_dd import plan
def check(tag,x,target,tol):
    row=setup(tag)
    m=row['m']
    k,q,p,u,y,r=words(x,tag)
    spec=plan(dict(correction(tag)[0]),row['mid'])
    a,b,w,L=domain(spec)
    hh=correction(tag)[1]
    s=2*p
    unencoded=s+hh[(s>>L)+len(hh)//2]
    assert np.all(unencoded>=-(1<<(w-1))) and np.all(unencoded<(1<<(w-1)))
    assert np.all((s>=a.min())&(s<=a.max()))
    assert np.array_equal(b[(s-a[0])//2],unencoded)
    assert np.all((b&1)==((a>>L)&1))
    # Recheck the integer predictor intervals on every full-width p from the derived domain.
    details=[]
    for both in spec['pred']:
        for pred in both:
            A,B,g=(pred[k] for k in ('A','B','s'))
            high=(b if pred['post'] else a)>>B
            h=np.full(len(high),pred['bias'],dtype=np.int32)
            for i,z in pred['terms'].items():
                h+=z*(np.bitwise_count((high&i).astype(np.uint32))&1).astype(np.int32)
            e=(b>>(A-g))-((a>>A)<<g)-h
            assert np.all((e>=0)&(e<(2<<g)))
            details.append(dict(A=A,B=B,post=pred['post'],g=g,minimum=int(e.min()),maximum=int(e.max()),exclusive_limit=2<<g))
    c=(b>>B)-(a>>B)
    if m==7 or L==7:
        neg=((b>>(B-2))&3)==3
        assert np.all(np.where(neg,-(c&1),c&1)==c)
    else:assert np.all((c==0)|(c==1))
    w=observable(y,k)
    z=lp((w+1)&~1,target,tol,32)
    return dict(design=row,reachable_p=int(len(np.unique(p))),full_width_domain=len(a),minimum_H=int((b-a).min()),
          maximum_H=int((b-a).max()),lift_bounds=details,top_carry_range=[int(c.min()),int(c.max())],
          ideal_rounding_on_router_word={k:z[k] for k in ('bound','margin','worst_x','charge','ratio')})
if __name__=='__main__':
    x=np.arange(1,N+1)
    target,tol=reference(x)
    out={}
    for name,i in [('output',7),('direct6',60),('dd7',71),('dd6',6)]:
        out[name]=check(i,x,target,tol)
        print(name,out[name]['ideal_rounding_on_router_word'],flush=True)
        Path('evidence/rounding.json').write_text(json.dumps(out,indent=2)+'\n')
