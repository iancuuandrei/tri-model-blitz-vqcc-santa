# SPDX-License-Identifier: Apache-2.0
"""Certify a local two-row product bound on actual reachable inputs,
rather than all hypothetical remainder-divisor pairs."""
from round_search import *

def prove():
    db=cache()
    cover=np.zeros((13,128,1024),bool)
    for sl in batches():
        a=db[sl]
        q=a['q'].astype(np.int64)
        v=q-128;d=2*q+1
        u=a['u'].astype(np.int64)^a['f']
        r=(1<<27)+u-3*d*(1<<17)
        for t in range(16,0,-1):
            if t<=13:
                a0=r>>(t-1)
                ok=(a0>=0)&(a0<1024)
                cover[t-1,v[ok],a0[ok]]=True
            r-=np.where(r<0,-d,d)<<t
    assert cover[7].all()
    # Double-width forward step on the full reachable affine face.
    v=np.arange(128,dtype=np.int64)[:,None]
    d=257+2*v
    R=np.arange(1024,dtype=np.int64)[None,:]
    r1=R-2*d;neg=r1<0;r2=r1-np.where(neg,-d,d)
    f=(r2>>9)&1
    parity=int(np.bitwise_xor.reduce(f.ravel()))
    assert parity==1
    return dict(input_count=N,total_on_face=128*1024,
      count_by_t={str(j+1):int(k.sum())for j,k in enumerate(cover)},
      full_face_at_t=8,v_bits=7,r_bits=10,
      xor_r2_bit9=parity,degree=17,forward_products_at_least=16,control=16,
      scope='Input only the divisor and local word on this cut. Forward output must include the same second remainder bit. No pre-retained nonlinear values or other auxiliary information.')
if __name__=='__main__':
    r=prove();print(r,flush=True);save('cube.json',r)
