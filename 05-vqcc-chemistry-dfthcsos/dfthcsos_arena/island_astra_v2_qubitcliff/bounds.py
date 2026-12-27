# SPDX-License-Identifier: Apache-2.0
"""Necessary rank conditions, computed without changing any verifier input."""
import numpy as np
from pathlib import Path
import json
CACHE=Path('../island_neon_real_femoco')
N=76
P,Q=np.tril_indices(N)
D=len(P)
S=np.where(P==Q,1.,np.sqrt(2.))
def load():
    with np.load(CACHE/'femoco_ref_cache.npz') as f, np.load(CACHE/'femoco_h2s_eigs.npz') as e:
        assert np.array_equal(f['rows'],P) and np.array_equal(f['cols'],Q) and np.array_equal(f['scale_pair'],S)
        return dict(f),dict(e)
def unpack(v):
    x=np.empty((*v.shape[:-1],N,N))
    x[...,P,Q]=x[...,Q,P]=v/S
    return x
def cross(a):
    t=unpack(a)
    out=np.empty((N,N,N,N))
    out[P,Q]=out[Q,P]=t/S[:,None,None]
    return out.transpose(0,2,1,3)
def stats(a):
    return [float(v) for v in np.percentile(a,[0,10,50,90,100])]
def main():
    f,e=load()
    h=f['H2_mat']
    eigs=e['all_eigs'][::-1]
    nor=np.linalg.norm(h)
    print('Cache',h.shape,nor,'sys',f['ecore'],f['beta_1'],'gap0',-22140.27335-f['ecore']+113*f['beta_1'])
    tails=np.sqrt(np.cumsum(eigs[::-1]**2)[::-1])
    out={'spectral_rank_required':{str(t):int(np.argmax(tails<=t)) for t in [.020,.0175,.01,.005]},'tails':{str(k):float(tails[k]) for k in (289,290,296,298,300,306,320,330,384,400,512)}}
    print(out)
    x=unpack(e['vecs'][:,:512].T.astype(float))
    sv=np.sort(abs(np.linalg.eigvalsh(x)),axis=1)[:,::-1]
    for b in (8,12,16,20,24,28,32,40,48,56):
        print('Mode norm loss',b,stats((sv[:300,b:]**2).sum(1)),(sv[:10,b:]**2).sum(1))
    i=(P==Q)*1.
    print('Trace bound',i@h@i,np.trace(h),i@h@i/np.trace(h))
    # Restrict the reshuffling to symmetric and antisymmetric pairs separately.
    t=cross(h)
    s=t[P[:,None],Q[:,None],P,Q]+t[P[:,None],Q[:,None],Q,P]
    s*=S[:,None]*S[None,:]/2
    p,q=np.tril_indices(N,-1)
    a=t[p[:,None],q[:,None],p,q]-t[p[:,None],q[:,None],q,p]
    del t
    ss=np.sort(abs(np.linalg.eigvalsh(s)))[::-1]
    aa=np.sort(abs(np.linalg.eigvalsh(a)))[::-1]
    print('Reshuffled symmetric, antisymmetric',np.linalg.norm(ss),np.linalg.norm(aa),np.hypot(np.linalg.norm(ss),np.linalg.norm(aa)))
    assert np.isclose(np.hypot(np.linalg.norm(ss),np.linalg.norm(aa)),nor)
    data={}
    for b in range(1,81):
        for r in range(1,6001):
            bound=np.hypot(np.linalg.norm(ss[r*b*(b+1)//2:]),np.linalg.norm(aa[r*b*(b-1)//2:]))
            if bound<=.020:
                data[b]={'min_R':r,'min_RB':r*b,'min_RC_at_C_eq_B':r*b}
                break
        if b in [8,12,16,20,24,28,32,40,48,56,60,64,76]: print('B cross',b,data.get(b))
    out['cross_rank']=data
    out['examples']=[]
    for r,b,c in [(18,24,18),(20,24,17),(24,20,17),(16,32,16),(32,16,16),(20,20,20),(27,16,16),(20,16,15)]:
        d=float(np.hypot(np.linalg.norm(ss[r*b*(b+1)//2:]),np.linalg.norm(aa[r*b*(b-1)//2:])))
        out['examples'].append(dict(R=r,B=b,C=c,pair=float(tails[r*min(b,c)]),cross=d))
    print(out['examples'])
    Path('rank_bounds.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
