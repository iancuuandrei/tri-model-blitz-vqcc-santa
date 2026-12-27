# SPDX-License-Identifier: Apache-2.0
"""Exact center ratios, powers, and an obstruction to a divisor-blind numerator."""
import math,json
import numpy as np
from fractions import Fraction as F
from pathlib import Path
N=3133452
def sweep(m):
    lo,hi=F(10),F(-10)
    rmin,rmax=1<<30,-1<<30
    u=2 if m==10 else 1
    rad=1<<max(9-m,0)
    for begin in range(1,N+1,131072):
        x=np.arange(begin,min(begin+131072,N+1),dtype=np.int64)
        n=x<<(2*((21-np.floor(np.log2(x)).astype(np.int64))//2))
        d=2*np.sqrt(n>>(20-2*m)).astype(np.int64)+1
        b=n*u*u
        assert np.all(((d-1)*rad)**2<=b) and np.all(((d+1)*rad)**2>b)
        A=(d*rad)**2
        R=b-A
        rmin=min(rmin,int(R.min()));rmax=max(rmax,int(R.max()))
        for i in [np.argmin(R/A),np.argmax(R/A)]:
            v=F(int(R[i]),int(A[i]))
            rec=dict(x=int(x[i]),n=int(n[i]),d=int(d[i]),delta=str(F(int(R[i]),u*u)),epsilon=str(v))
            if v<lo:lo=v;bottom=rec
            if v>hi:hi=v;top=rec
    # Certify extrema by exact integer comparisons, independent of the provisional float extrema.
    for begin in range(1,N+1,131072):
        x=np.arange(begin,min(begin+131072,N+1),dtype=np.int64)
        n=x<<(2*((21-np.floor(np.log2(x)).astype(np.int64))//2))
        d=2*np.sqrt(n>>(20-2*m)).astype(np.int64)+1
        b=n*u*u
        A=(d*rad)**2;R=b-A
        assert np.all(R*lo.denominator>=A*lo.numerator) and np.all(R*hi.denominator<=A*hi.numerator)
    E=max(-lo,hi);cr=F(1,(2<<m)+1)
    assert (1-cr)**2==1+lo and (1+cr)**2>=1+hi
    res=dict(count=N,minimum=bottom,maximum=top,abs_epsilon=str(E),scaled_delta=[rmin,rmax],denominator=u*u)
    for method,g in [('CR',cr),('DD',E/2)]:
        row={'abs_u':str(g)}
        for p in (2,3,4):
            t=g**p*(1<<24)
            a=t*(F(math.comb(2*p,p),1<<p) if method=='DD' else 1)
            row[p]=dict(raw_over_tol=str(t),weighted_over_tol=str(a),raw=float(t),weighted=float(a))
        res[method]=row
    # Same scaled delta/d, same k, two incompatible normalized numerators.
    ds=[d for d in range((2<<m)+1,(4<<m),2) if (d*(d+1)*rad*rad)%(u*u)==0 and (d*(d+1)*rad*rad)//(u*u)<=N]
    a,b=ds[0],ds[-1]
    tol=F(1,1<<24)
    assert F(b,b+1)*(1-tol)**2>F(a,a+1)*(1+tol)**2
    res['omit_div2']={'d':[a,b],'x':[d*(d+1)*rad*rad//(u*u) for d in [a,b]],'delta_over_d':str(F(rad*rad,u*u)),
                       'numerator_gap_over_tol':(math.sqrt(b/(b+1))-math.sqrt(a/(a+1)))*2**24}
    return res
if __name__=='__main__':
    data={}
    for m in (8,9,10,7,6,5):
        d=data[m]=sweep(m)
        print(m,d['abs_epsilon'],[round(d[k][i]['weighted'],6) for k in ['CR','DD'] for i in (2,3,4)],d['omit_div2'])
        Path('analysis/residuals.json').write_text(json.dumps(data,indent=2)+'\n')
