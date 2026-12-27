# SPDX-License-Identifier: Apache-2.0
"""A posteriori rank-B witness using a PSD orbital test matrix."""
import numpy as np
from bounds import CACHE,unpack,cross,N,D,P,Q,S
from pathlib import Path
import json

def projected(a):
    s,v=np.linalg.eigh(unpack(a))
    z=(v*np.maximum(s,0.))@v.T
    z=z[P,Q]*S
    return z/np.linalg.norm(z)
def operator(h):
    t=cross(h)
    m=t[P[:,None],Q[:,None],P,Q]+t[P[:,None],Q[:,None],Q,P]
    m*=S[:,None]*S[None,:]/2
    return m
def optimize(h,m,b,a,steps):
    mat=h-b*m
    # Maximize the witness violation on the PSD unit sphere, keeping
    # all returned lower bounds valid independently of optimality.
    best=(-np.inf,None)
    st=.1
    val=a@mat@a
    for _ in range(steps):
        g=mat@a
        z=projected(a+st*(g-val*a))
        nv=z@mat@z
        if nv>val:
            a,val=z,nv
            st*=1.25
        else:st*=.5
        t=np.linalg.eigvalsh(unpack(a))
        den=np.sqrt((1+b*b/2)*(t@t)**2+(b*b/2-2*b)*np.sum(t**4))
        result=val/den
        if result>best[0]:best=(result,a)
    return best
def main():
    with np.load(CACHE/'femoco_ref_cache.npz') as data:h=data['H2_mat']
    mm=operator(h)
    ident=(P==Q)*1.
    ident/=np.linalg.norm(ident)
    e=np.eye(N)
    stats=[]
    tests={}
    a=ident
    for b in [10,12,14,16,18,20,22,24,26,28,30,32,36,40,44,48,54]:
        val,a=optimize(h,mm,b,a,80)
        # Re-evaluate the exact witness as a full dense matrix.
        t=unpack(a)
        assert np.min(np.linalg.eigvalsh(t))>=-1.e-12
        z=np.outer(a,a)-b*(t[P[:,None],P]*t[Q[:,None],Q]+t[P[:,None],Q]*t[Q[:,None],P])*(S[:,None]*S[None,:]/2)
        bound=float(np.sum(z*h)/np.linalg.norm(z))
        assert np.isclose(bound,val,rtol=1.e-8,atol=1.e-10)
        print(b,bound,'ratio',(a@h@a)/(a@mm@a),flush=True)
        stats.append(dict(B=b,lower_bound=max(0.,bound),excludes=bool(bound>.02000001)))
        tests[str(b)]=a
    Path('witness.json').write_text(json.dumps(stats,indent=2))
    np.savez('witness.npz',**tests)
if __name__=='__main__':main()
