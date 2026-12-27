# SPDX-License-Identifier: Apache-2.0
"""Distance to a relaxation which merges the groups into two supergroups."""
import json
from scipy.linalg import qr,svd
from raw import *
from angles import from_words
def partition(u,M,norm):
    u=u.astype(float).reshape(-1,76)
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    return u[:,i]*u[:,j]*fac
def bound(P,cut,M,norm):
    A=qr(P[:cut].T,mode='economic')[0]
    B=qr(P[cut:].T,mode='economic')[0]
    U,s,Vt=svd(A.T@B,full_matrices=True)
    A=A@U
    B=B@Vt.T
    left=A.T@M@A
    right=B.T@M@B
    cross=np.outer(s,s)
    assert cross.max()<1-1.e-9
    d=right.copy()
    d[:cut,:cut]-=cross*left
    d[:cut,:cut]/=np.sqrt(1.-cross**2)
    projected=(left*left).sum()+(d*d).sum()
    return float(np.sqrt(max(0,norm-projected))),float(s.max())
if __name__=='__main__':
    M=np.load('reference.npz')['v']
    norm=float(np.vdot(M,M))
    results={}
    for name in ['warm7','seed7','deepmix111','deepmix105','r8b118c54','r8b111c54','r7b127c62','r12b79c36','r10b94c43','wide133','seed8','lowrank45','lowrank46','lowrank47','lowrank48']:
        z=np.load(name+'.npz',allow_pickle=False)
        if 'V' in z:
            u,w=z['V'],z['W']
            exact=float(z['err2'])
        else:
            w=z['w']
            q=z['angle_words']
            if q.ndim==2:q=q[76:].reshape(*w.shape[:2],75)
            u=from_words(q,int(z['bits']))
            info=json.loads(Path(name+'.json').read_text())
            exact=info.get('raw_error_2',info.get('error_2'))
        P=partition(u,M,norm)
        r,b,c=w.shape
        loss,maxcos=bound(P,(r//2)*b,M,norm)
        assert loss<=exact+1.e-8
        results[name]=dict(shape=w.shape,first_groups=r//2,two_block_lower_bound_Ha=loss,largest_principal_cosine=maxcos,achieved_Ha=exact)
        print(name,results[name],flush=True)
        Path('partition-bound.json').write_text(json.dumps(results,indent=2)+'\n')
