# SPDX-License-Identifier: Apache-2.0
"""Search either side of the cyclic interchange for the same masked code."""
from aliasterm import *
def vec(cols,q):
    h=0
    for j,u in enumerate(cols):
        if (q>>j)&1:h^=u
    return h
def combos(cols):
    D={}
    for i in range(1<<len(cols)):
        a=vec(cols,i)
        if a not in D or i.bit_count()<D[a].bit_count():D[a]=i
    return D
def options():
    x,k,q,p,u,y,r,o=rows()
    w=observable(y,k);b0,e0=slack(x,w,o)
    g=fit()['margin'];f=k==9
    b1,e1=slack(x,w^(f.astype(I)<<11),o)
    assert np.min(np.maximum(b0,b1))>=g
    need=pack((b0<g)[f]);forbid=pack((b1<g)[f])
    Z=[pack((y[f]>>i)&1)for i in range(24)]
    As=[Z[j+1]^Z[j+2]for j in range(0,24,4)]
    Bs=[Z[j+1]^Z[j+3]for j in range(0,24,4)]
    Cs=[Z[j+0]^Z[j+3]for j in range(0,24,4)]
    A=combos([4095]+As+Bs);B=combos([4095]+Cs+Bs)
    opts=[]
    def terms(i):
        return [bool(i&1),[j for j in range(6)if i>>(j+1)&1],[j for j in range(6)if i>>(j+7)&1]]
    for key in A:
        if key&forbid or need&~key or key not in B:continue
        indexes=[i+4 for i in range(12)if key>>i&1]
        z=w.copy();z[np.array(indexes)-1]^=2048
        m,err=slack(x,z,o)
        row=dict(labels=indexes,enter=terms(A[key]),leave=terms(B[key]),
             cost=A[key].bit_count()+B[key].bit_count(),min_margin=int(m.min()),
             changed=[dict(x=i,baseline_error=int(e0[i-1]),error=int(err[i-1]),allowance=int(m[i-1]+abs(err[i-1])))for i in indexes])
        assert min(m)>=g
        opts.append(row)
    opts.sort(key=lambda t:(t['cost'],len(t['labels']),t['labels']))
    print('options',len(A),len(B),len(opts),str(opts[:1])[:480],flush=True)
    write('aliasjoin',dict(num_enter=len(A),num_leave=len(B),overlap=len(A.keys()&B.keys()),need=need,forbid=forbid,
             options=opts,component='control corrections evaluated on k9, zero on k8 by construction'))
if __name__=='__main__':options()
