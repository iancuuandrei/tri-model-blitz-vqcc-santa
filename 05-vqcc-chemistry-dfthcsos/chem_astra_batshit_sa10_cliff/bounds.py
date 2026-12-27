# SPDX-License-Identifier: Apache-2.0
"""Additional necessary rank tests from the symmetric and antisymmetric reshufflings."""
from raw import *
import json
def compute():
    f=np.load('reference.npz')
    ix=np.zeros((n,n),np.int32)
    ix[i,j]=ix[j,i]=np.arange(len(i))
    h=f['v']/fac[:,None]/fac[None,:]
    # The matrix with (ij,kl) entry G_{ik,jl} commutes with transpose.
    def block(sign):
        u,v=(i,j) if sign>0 else np.tril_indices(n,-1)
        a=h[ix[u[:,None],u],ix[v[:,None],v]]
        a+=sign*h[ix[u[:,None],v],ix[v[:,None],u]]
        if sign>0:
            s=np.where(u==v,np.sqrt(.5),1.)
            a*=s[:,None];a*=s[None,:]
        assert np.max(abs(a-a.T))<1.e-10
        eig=np.linalg.eigvalsh(a)
        return np.r_[np.cumsum(np.sort(eig**2))[::-1],0.]
    tm=block(-1);tp=block(1)
    d=f['d'];tg=np.r_[np.cumsum(np.maximum(d[::-1],0)**2)[::-1],0.]+np.minimum(d,0)@np.minimum(d,0)
    assert abs(tp[0]+tm[0]-d@d)<2.e-9
    np.savez('bounds.npz',minus=tm,plus=tp,gram=tg)
    def spectral(r,b,c):
        l=min(b,76)
        return np.sqrt(max(tg[min(len(tg)-1,r*min(c,b))],tm[min(len(tm)-1,r*l*(l-1)//2)]+tp[min(len(tp)-1,r*l*(l+1)//2)]))
    rows={str((r,b,c)):spectral(r,b,c)*1000 for r,b,c in [(15,63,26),(30,31,13),(290,1,1),(135,7,3),(158,6,2),(31,14,10),(10,94,38),(12,79,32),(16,59,24)]}
    result=dict(minimum_gram_rank=int(np.where(tg<=.02**2)[0][0]),minimum_plus_rank=int(np.where(tp<=.02**2)[0][0]),minimum_minus_rank=int(np.where(tm<=.02**2)[0][0]),norm2_gram=float(d@d),norm2_reshuffled=float(tm[0]+tp[0]),bounds_mHa=rows)
    print(result,flush=True)
    Path('bounds.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':compute()

