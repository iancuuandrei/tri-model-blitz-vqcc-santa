# SPDX-License-Identifier: Apache-2.0
"""FP64 refit and raw official replay of integer tables. CUDA hidden, one thread."""
from receipt92 import *
from physics import gauge,one_grid,polish_one,absorb_one,matched,summary
from refit102 import audit_refit
import gc
def canonical(q,e):
    assert q.dtype==np.uint8 and np.max(q)<128
    g,sg=gauge(q,e)
    signed=(g.astype(int)+64)%128-64
    assert signed.min()>=-32 and signed.max()<=31
    err=abs(decode(g,e)-sg[:,None]*decode(q,e)).max()
    assert err<2.e-12
    return g,err
def make(raw,src,dst,cycles):
    z=np.load(src)
    q,w,e=z['q'],z['w'],z['e']
    q,err=canonical(q,e)
    u=decode(q,e)
    w,stats=audit_refit(u,w,raw.M,cycles)
    print(src,stats['before_mHa'],stats['after_mHa'],stats['balance_mHa2'],stats['gains_mHa2'][-1],flush=True)
    y=tensor(u,w,np.arange(len(q)).reshape(w.shape[:2]))
    o,_=raw.offsets(y,w)
    h=raw.base-unpack(o.ravel()@y)
    good=stats['after_mHa']<20.
    one=one_grid(h,e,share=.082 if good else .12,inner=50 if good else 26)
    one,rows,e1=polish_one(h,one,e,rounds=10 if good else 2)
    if e1>.0198:o=absorb_one(raw,y,w,o,rows)
    full,err2=canonical(np.vstack((one,q)),e)
    # Do not change the fitted Gram or correct its scale in the scorer.
    np.savez(dst,brot=np.int64(7),tree_edges=e.astype('<i8'),angle_words=full,
             U=decode(full[76:],e).reshape(*w.shape[:2],76),W=w,H2_I=o+w.sum(1),
             H1_I=raw.fixed['H1_I'],Hsym_lower=raw.fixed['Hsym_lower'])
    return dict(source=src.relative_to(HERE).as_posix(),input_sha=digest(src),max_sign_error=max(err,err2),signed_range=[int(((full.astype(int)+64)%128-64).min()),int(((full.astype(int)+64)%128-64).max())],refit=stats)
def run(names,cycles=32):
    checkenv()
    raw=Raw();raw.dual()
    work=[]
    for name in names:
        folder=HERE/'runs'/name
        folder.mkdir(parents=True,exist_ok=True)
        src=HERE/'inputs/shl9.npz' if name=='SHL_refit' else folder/'snap.npz'
        dst=folder/'table.npz'
        info=make(raw,src,dst,cycles)
        work.append((folder,info))
        gc.collect()
    del raw
    gc.collect()
    v=ref.load_reference(ref.check_fcidump())
    fix=ref.load_fixed_shifts()
    for folder,info in work:
        rec=table(folder/'table.npz',(v,fix))
        score=rec['official']
        assert abs(1000*score['error_2']-info['refit']['after_mHa'])<1.e-7
        rec.update(**info,reference_reparsed=True,e1_mHa=score['error_1']*1000,e2_mHa=score['error_2']*1000)
        savejson(folder/'cpu.json',rec)
        print(folder.name,rec['passes'],rec['official'],rec['process']['peak_host_bytes'],flush=True)
        gc.collect()
if __name__=='__main__':run(sys.argv[1:])
