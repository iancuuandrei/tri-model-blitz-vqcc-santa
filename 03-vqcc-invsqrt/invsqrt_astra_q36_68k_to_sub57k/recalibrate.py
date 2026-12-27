# SPDX-License-Identifier: Apache-2.0
"""Reproduce the full-domain LP and the independent carry-bound diagnostics."""
from survey import *
from router import observable
from numeric import main
from folded import correction
from scale_trials import make_rows
from vendor import imodel as M


def bounds(p,H):
    t,z,pair,w,L,f,cb=pieces(H)
    ix=(p>>7)+2048
    q5=pair(5,7)+2*pair(5,6)
    q4=sum(pair(4,8-i)<<i for i in range(4))
    q3=sum(pair(3,9-i)<<i for i in range(6))
    if H==5:
        v=(p&127)+(q5+(cb>>1)+11+q4+32+q3+2)[ix]
        return dict(proposed_max=int(v.max()),proposed_first_x=int(v.argmax()+1))
    # Exact low contribution immediately after W3, with temporary parity.
    lo=2*(p&127)
    # W5 omits the carry-in sign and the absolute cube low bit.
    extra=2*q5+cb-(t<0).astype(int)-(np.abs(cb)&1 ^ (t<0).astype(int))+24
    low0=((np.abs(cb)&1)^(t<0).astype(int))
    extra+=low0+(2*q4+pair(4,9))+64+pair(5,8)+(2*q3+pair(3,10))+pair(6,7)
    v=lo+extra[ix]
    assert v.max()<512 and v.min()>=0
    return dict(emitted_max=int(v.max()),emitted_first_x=int(v.argmax()+1))

def run():
    t=Chart('root')
    h=exact(4,-4,13)
    assert np.array_equal(h,correction())
    r=evaluate(t,h,mode=4)
    baseline=json.loads((ROOT/'analysis/fit.json').read_text())
    out=dict(used=brief(r),identical_angles=all(r[k]==baseline[k] for k in ['mask','angles','bias','delta']))
    print(out,flush=True)
    (ROOT/'tmp/refit.json').write_text(json.dumps(r,indent=2)+'\n')
    out.update(bounds(t.p,4))
    p=t.p.copy()
    k,q,D=make_rows()
    D^=((k==8)|(k==9)).astype(int)
    p[:255]=M.quotient(M.div2(q,D)[0])[1]
    out.update(bounds(p,5))
    t.raw=p[:255].copy()
    h=exact(5,-2,14)
    t.prepare(h,(0,0,0,0),4)
    m=1<<20
    t.w[:m]=observable(t.w[:m]>>t.k[:m],t.k[:m])
    u=2*p[:255]+h[(p[:255]>>7)+2048]
    y,_=main(q,u^((k==9)|(k==10)).astype(int))
    t.w[:255]=observable(y,k)
    t.error=((t.w.astype(np.uint64)<<28)-t.tar).view(np.int64)
    out['study_h5']=[brief(t.fit(j)) for j in (0,1)]
    print(out,flush=True)
    (ROOT/'tmp/recalibrate.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
