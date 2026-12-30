# SPDX-License-Identifier: Apache-2.0
"""Verify canonical and physical grids using the unmodified evaluator in a separate CPU process."""
import os,sys,json,subprocess
from pathlib import Path
from readback import np, digest, HERE, dm
from orientation import controls,G16,SEED,plant,pure,sign_certificate
from v7_tools80 import modes,check_syndromes
def cpu_env():
    return dict(os.environ,CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
def save(p,rec):
    Path(p).write_text(json.dumps(rec,indent=2,default=lambda v:v.item(),allow_nan=False)+'\n')
def evaluate(p):
    return json.loads(subprocess.check_output([sys.executable,'-B',str(HERE/'readback.py'),str(p)],env=cpu_env()))
def widths(post,tree):
    n=len(post)
    prev=np.zeros((n,5),'u1')
    widths=[]
    for k in range(15):
        y=post[:,5*k:5*k+5]
        from tail83 import extend
        xx,yy=extend(prev,y)
        m,L=modes(xx,yy)
        mp,Lp=modes(xx,yy,physical=True)
        assert (mp,Lp)==(m,L)
        synd=check_syndromes(prev,y)
        widths.append(dict(batch=k,m=m,L=L,additive_tail=list(modes(prev,y)),completion_size=len(xx),m_physical=mp,L_physical=Lp,failed_quads=int(np.any(synd,axis=2).sum())))
        prev=y
    safe=sign_certificate(tree)
    return dict(A=n,G16=G16,gauge=controls(n),bank_size=16,mixed_at_M16=pure(post),post_sign_m16=[x['m'] for x in widths],
            post_sign_L16=[x['L'] for x in widths],loaders=widths,safe_edges=int(safe.sum()),safe_transitions=sum(int(safe[k-5:k+5].all()) for k in range(5,75,5)))
def verify_release(path,check_base=False,repeat=False,rec=None):
    path=Path(path)
    if not rec or repeat:rec=evaluate(path)
    assert rec['gate'] and rec['archive_sha256']==digest(path)
    with np.load(path,allow_pickle=False) as z:
        q=z['angle_words'];tree=z['tree_edges']
    raw=dm.reconstruct_u_vectors(q.astype('f8')/64,tree)
    post,u=plant(q,tree)
    err=float(np.max(np.minimum(np.max(abs(raw-u),axis=1),np.max(abs(raw+u),axis=1))))
    assert err<1e-13
    import hashlib
    assert hashlib.sha256(post.tobytes()).hexdigest()==rec['post_sha256']
    info=widths(post,tree)
    cp=path.with_suffix('.constraints.json')
    meta=json.loads(cp.read_text()) if cp.exists() else dict(plans=[])
    if meta['plans']:
        from chain import check
        check(post,meta['plans'])
        for p in meta['plans']:
            assert info['post_sign_m16'][p['batch']]<=30-p['k']
    meta.update(sha256=digest(path),bank_size=16,frame='post_sign',gauge=controls(len(q)),G16=G16,gauge_seed=SEED,
        mixed_at_M16=pure(post),archive_frame='physical' if np.array_equal(q,post) else 'canonical')
    save(cp,meta)
    save(path.with_suffix('.widths.json'),dict(info,archive_sha256=digest(path),max_vector_error=err))
    save(path.with_suffix('.official.json'),rec)
    return rec
if __name__=='__main__':
    for p in sys.argv[1:]:print(p,verify_release(p)['official'])


