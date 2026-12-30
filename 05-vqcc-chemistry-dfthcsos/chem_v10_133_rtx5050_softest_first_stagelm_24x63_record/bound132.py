# SPDX-License-Identifier: Apache-2.0
"""A posteriori strong convexity bound on the relaxed group covariance fit."""
from chemistry import *
from scipy import linalg as la
import coupled as co
def bound(key):
    path=ROOT/'exports'/f'{key}.npz'
    block=json.loads(Path(f'receipts/{key}_block.json').read_text())
    assert block['file_sha256']==sha(path)
    with np.load(path) as z:
        U=co.decode(z['angle_words'][N:],z['tree_edges'])
        r,b,c=z['W'].shape
    P=co.proj(U).reshape(r,b,D)
    Z=np.linalg.solve(np.linalg.cholesky(P@tr(P)),P).reshape(-1,D)
    K=Z@Z.T
    mineig=float(la.eigvalsh(K,subset_by_index=(0,0))[0])
    # Round down for the numerical test. Use the actual diagonal block error.
    q=mineig*.99
    la.cholesky(K-q*np.eye(len(K)))
    diag=K.reshape(r,b,r,b).transpose(0,2,1,3)[np.arange(r),np.arange(r)]
    err=float(max(map(la.norm,diag-np.eye(b))))
    lower=q*(2*(1-err)-q)
    assert lower>0
    history=[]
    for row in block['history']:
        # For symmetric block A and S=K-qI PSD, tr(AKAK)
        # = tr(ASAS) + 2 q tr(A^2 K) - q^2 ||A||^2.
        # The first term is a squared norm and K_rr is within err of I.
        gap2=(1000*row['normal_residual'])**2/lower
        lo=np.sqrt(max(0.,row['residual_mHa']**2-gap2))
        history.append(dict(steps=row['steps'],lower_mHa=lo,upper_mHa=row['residual_mHa']))
    numeric_lower=max(max(x['lower_mHa'] for x in history),max(x['lower_mHa'] for x in block['history']))
    out=dict(sha256=sha(path),minimum_gram_eigenvalue=mineig,q=q,block_error=err,curvature_lower=lower,lower_mHa=numeric_lower,upper_mHa=min(x['upper_mHa'] for x in history),history=history,rss=peak())
    assert out['lower_mHa']<=out['upper_mHa']+1e-8
    print(key,out,flush=True)
    save(f'receipts/{key}_bound.json',out)
if __name__=='__main__':
    for key in sys.argv[1:]:bound(key)

