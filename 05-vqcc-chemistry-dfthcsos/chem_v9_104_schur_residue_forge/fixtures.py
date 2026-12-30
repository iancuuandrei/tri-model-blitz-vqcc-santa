# SPDX-License-Identifier: Apache-2.0
"""Read the pinned checkpoints and call official one-body kernels without materializing N**4."""
from pathlib import Path
import numpy as np
import sys
import hashlib
import psutil

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
STRIKE = HERE.parent
K = STRIKE / 'chem_astra_gpu101_r10_r9_shape_cliff_sub250m'
CACHE = K / 'fci_cache'
OFFICIAL = BASE / 'data/official/verifiers/dfthcsos/scoreinfra'
sys.path.insert(0, str(OFFICIAL))
import dfthc_math as dm
FILES = {'100': STRIKE / 'chem_astra100_certify_gpu98_260m_allgreen/release/submission.npz',
         'k212': K / 'runs/depth9/k212/corrected.npz',
         '60': STRIKE / 'chem_astra_v4apex_rtx5050_allgreen/submission_28_63_24_tight.npz'}
UPPER = -22140.27335  # E_SOS + E_gap in the certified reference
def peak():
    return psutil.Process().memory_info().peak_wset

def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def load(name):
    with np.load(FILES['100']) as fixed:
        S = dm.symmetric_from_lower(fixed['Hsym_lower'],76).astype(float)
        beta = float(fixed['H1_I']) - .5*np.trace(S)
    with np.load(FILES['k212' if name=='T212' else name]) as d:
        if 'w' in d:
            u,w,o,e = (d[k] for k in ('u','w','o','edges'))
            if name=='T212':
                u,w,e = (np.load(K/f'runs/T212_refined/{a}.npy') for a in ('u','w','edges'))
            q = None
        else:
            q,w,e = (d[k] for k in ('angle_words','W','tree_edges'))
            u = dm.reconstruct_u_vectors(q[76:]/64,e)
            o = d['H2_I'] - w.sum(1)
    u = u.reshape(*w.shape[:2],76)
    u = u/np.linalg.norm(u,axis=2,keepdims=True)
    X = dm.reconstruct_x(u,w)
    X = np.tril(X) + np.tril(X,-1).swapaxes(-1,-2)
    h,ne,ec = (np.load(CACHE/f'{k}.npy') for k in ('h1_thc','electrons','ecore'))
    return u,w,e,q,(h,S,beta,int(ne),o,X),float(ec)

def metrics(rows,w,args,ec):
    h,S,beta,ne,o,X=args
    v=np.linalg.eigvalsh(dm.build_h1_prime(*args))
    lam=np.abs(v).sum()+dm.lambda_h2(w,o)
    sos=ec-ne*beta-(abs(v).sum()-v.sum())-.5*np.sum(o**2)
    gap=UPPER-sos
    eff=np.sqrt(gap*(2*lam-gap))
    exact=dm._exact_lambda_eff(v,w,o,beta,ec,ne,UPPER)
    assert exact is not None and abs(exact-eff)<1.e-7
    rows=rows/np.linalg.norm(rows,axis=1,keepdims=True)
    return dict(e1_mHa=1000*dm.h1_thc_reconstruction_error(rows,*args),Lambda=lam,
                E_gap=gap,lambda_eff=eff,decimal_lambda_eff=exact)

if __name__=='__main__':
    for name in FILES:
        u,w,e,q,a,ec=load(name)
        h=dm.build_h1_prime(*a)
        v,r=np.linalg.eigh(h)
        print(name,metrics(dm.reconstruct_u_vectors(q[:76]/64,e) if q is not None else r.T,w,a,ec))
        print(np.round(v,5),np.linalg.norm(v), 'Wnorm',np.linalg.norm(a[-2]),'shift',a[2])
        del a,h
    print(peak())
