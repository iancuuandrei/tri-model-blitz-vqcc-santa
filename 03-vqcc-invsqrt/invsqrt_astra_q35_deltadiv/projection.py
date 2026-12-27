# SPDX-License-Identifier: Apache-2.0
"""Reproduce the supplied projection, adding the first 15 x and recording deterministic counterexamples."""
from model import *
import json

def compare(m):
    x=np.arange(1,NMAX+1,dtype=np.int64)
    k,n,d,a=domain(x,m)
    eps=a/((d*d)<<(18-2*m))
    p=np.rint(-(1<<26)*eps).astype(np.int64)
    corr=(1<<27)*(.375*eps**2-.3125*eps**3+(35/128)*eps**4-(63/256)*eps**5)
    h=np.rint(corr).astype(np.int64)
    U=p+h
    y=(((U+(1<<27))<<m)+(d>>1))//d
    word=(y<<k)&((1<<36)-1)
    target=1/np.sqrt(x)
    err=word/2**36-target
    err=err-np.rint(err)
    ratio=np.abs(err)*(1<<24)/target
    res=dict(m=m,count=len(x),max_ratio=float(ratio.max()),worst_x=int(ratio.argmax())+1,
             max_ratio_first15=float(ratio[:15].max()),failures=int((ratio>1).sum()),
             sign_width=27-m,algebraic_peak=int(U.max()),maximum_signed=(1<<(26-m))-1,
             overflow_count=int(np.sum(U>=(1<<(26-m)))),overflow_examples=(x[U>=(1<<(26-m))][:20]).tolist())
    def example(labels,other):
        order=np.argsort(labels,kind='stable')
        t=labels[order]
        z=other[order]
        ii=np.flatnonzero((t[:-1]==t[1:])&(z[:-1]!=z[1:]))
        if len(ii)==0:return None
        return [dict(x=int(x[j]),q=int(d[j]>>1),P=int(p[j]),C=int(h[j]),U=int(U[j])) for j in order[ii[0]:ii[0]+2]]
    res['one_P_multiple_U']=example(p,U)
    res['one_U_multiple_P']=example(U,p)
    res['one_q_U_multiple_P']=example((U<<m)+(d>>1),p)
    return res
if __name__=='__main__':
    data=[compare(m) for m in (6,5)]
    print(json.dumps(data,indent=2))
    Path('analysis/projection.json').write_text(json.dumps(data,indent=2))
