# SPDX-License-Identifier: Apache-2.0
"""Replay selected saved refits and lower-bound e2 over all W on those fixed words."""
from chem127 import *
from scipy.linalg import cho_factor,cho_solve
def lower(u):
    v=u[76:].copy()
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    gram=v@v.T
    gram*=gram
    try:g=cho_factor(gram,check_finite=False)
    except np.linalg.LinAlgError:g=None
    m=np.load(D/'M.npy',mmap_mode='r')
    y=m[:,ii==jj].copy(order='C')
    del m
    rhs=np.empty((len(v),76))
    for k in range(0,len(v),96):rhs[k:k+96]=packed(v[k:k+96])@y
    sol=cho_solve(g,rhs,check_finite=False) if g is not None else np.linalg.lstsq(gram,rhs,rcond=1e-13)[0]
    for k in range(0,len(v),96):
        y-=packed(v[k:k+96]).T@sol[k:k+96]
    return dict(lb_mHa=1000*float(np.linalg.norm(y)),normal_equation_error=float(np.linalg.norm(rhs-gram@sol)),minimum_cholesky_pivot=float(np.min(np.diag(g[0]))) if g is not None else None,peak=peak())
if __name__=='__main__':
    out={}
    for a in [1588,1501,1219]:
        w,s,ref=get(a)
        for tag in ['rm3','180']:
            records=[json.loads(p.read_text()) for p in Path('chem').glob(f'{a}_{tag}_batch*.json')]
            best=min(records,key=lambda r:r['refit']['e2'])['case']
            for key in [best,tag+'_top6']+(['rm3_top2'] if tag=='rm3' else []):
                name=f'{a}_{key}'
                row=json.loads(Path('chem',name+'.json').read_text())
                with np.load(Path('chem',name+'.npz')) as z:
                    u=vectors(z['angle_words'],s['tree_edges'])
                    W=z['W'];o=z['H2_I']-W.sum(1)
                replay=metrics(u,W,o)
                assert all(abs(replay[key]-row['refit'][key])<1e-6 for key in ['e1','e2'])
                result=lower(u)
                assert 20<result['lb_mHa']<replay['e2']
                out[name]=dict(**result,replay=replay)
                print(name,result,flush=True)
                save('bounds.json',out)
