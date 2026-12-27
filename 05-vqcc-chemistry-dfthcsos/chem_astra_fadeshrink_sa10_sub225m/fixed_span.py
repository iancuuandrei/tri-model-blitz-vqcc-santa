# SPDX-License-Identifier: Apache-2.0
"""Optimistic residual lower bound for a fixed set of projector directions.
Drop all group restrictions on the coefficient matrix. Retain the PSD rank cap.
"""
import json
from angles import from_words
from raw import *
from scipy.linalg import qr,eigvalsh
def floor(u,w,M,ms):
    r,b,c=w.shape
    u=u.astype(float).reshape(-1,76)
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    P=u[:,i]*u[:,j]*fac
    Q,_=qr(P.T,mode='economic',check_finite=True,overwrite_a=True)
    projected=(Q.T@M)@Q
    eig=eigvalsh(.5*(projected+projected.T))
    kept=np.maximum(eig[-r*c:],0.)
    loss=np.sqrt(max(0.,ms-float(kept@kept)))
    return dict(shape=list(w.shape),columns=int(Q.shape[1]),rank_cap=r*c,
                relaxed_error_2_Ha=float(loss),exceeds_gate_by_over_1uHa=bool(loss>.020001))
if __name__=='__main__':
    M=np.load('reference.npz')['v']
    ms=float(np.vdot(M,M))
    rows={}
    for name in ['seed7','warm7','wide133','deepmix111','deepmix105','r8b118c54','r8b111c54','r7b127c62','r15b63c28','r12b79c36','r10b94c43','lowrank48','lowrank45','r15b63c26','r15b63c27','r15b63c29','r15b63c30','seed8','wide137','seed9']:
        z=np.load(name+'.npz',allow_pickle=False)
        if 'V' in z:
            u,w=z['V'],z['W']
            exact=float(z['err2'])
        else:
            w=z['w']
            q=z['angle_words']
            if q.ndim==2:
                q=q[76:].reshape(*w.shape[:2],75)
            u=from_words(q,int(z['bits']))
            info=json.loads(Path(name+'.json').read_text())
            exact=info.get('raw_error_2',info.get('error_2'))
        row=floor(u,w,M,ms)
        row['achieved_error_2_Ha']=float(exact)
        assert row['relaxed_error_2_Ha']<=exact+1e-8
        print(name,row,flush=True)
        rows[name]=row
        Path('fixed-span.json').write_text(json.dumps(rows,indent=2)+'\n')
