# SPDX-License-Identifier: Apache-2.0
"""Sensitivity test of one-body closure after fixed-W quantization. No change to the two-body coefficients."""
from score102 import *
from physics import soften
def improve(key):
    checkenv()
    p=HERE/'runs'/key
    base=json.loads((p/'cpu.json').read_text())
    assert base['sha256']==digest(p/'table.npz')
    z=np.load(p/'table.npz')
    q,w,e=z['angle_words'][76:],z['W'],z['tree_edges']
    raw=Raw();raw.dual()
    u=decode(q,e)
    y=tensor(u,w,np.arange(len(q)).reshape(w.shape[:2]))
    orig=raw.offsets(y,w)[0]
    trials=[]
    best=float('inf')
    for kappa in (.10,.19,.28):
        o=soften(raw,y,orig,kappa)
        h=raw.base-unpack(o.ravel()@y)
        one,rows,start=polish_one(h,one_grid(h,e,share=.057,inner=56),e,rounds=10)
        o=absorb_one(raw,y,w,o,rows,cut=.01945)
        h=raw.base-unpack(o.ravel()@y)
        one,rows,err=polish_one(h,one,e,rounds=3)
        trials.append(dict(kappa=kappa,initial=start*1e3,e1_mHa=err*1e3))
        print(key,trials[-1],flush=True)
        if err<best:
            best=err
            full,maxerr=canonical(np.vstack((one,q)),e)
            np.savez(p/'onecheck.npz',brot=np.int64(7),tree_edges=e,angle_words=full,U=decode(full[76:],e).reshape(*w.shape[:2],76),
                W=w,H2_I=o+w.sum(1),H1_I=raw.fixed['H1_I'],Hsym_lower=raw.fixed['Hsym_lower'])
        if best<.0198:break
    del raw,y
    gc.collect()
    v=ref.load_reference(ref.check_fcidump())
    r=table(p/'onecheck.npz',(v,ref.load_fixed_shifts()))
    assert abs(r['official']['error_2']-base['official']['error_2'])<1e-12
    assert np.array_equal(np.load(p/'onecheck.npz')['W'],w)
    assert abs(r['official']['error_1']-best)<1e-10
    r.update(reference_reparsed=True,trials=trials,base=base['sha256'])
    savejson(p/'onecheck.json',r)
    print(key,r['official'],flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:
        improve(name)
        gc.collect()
