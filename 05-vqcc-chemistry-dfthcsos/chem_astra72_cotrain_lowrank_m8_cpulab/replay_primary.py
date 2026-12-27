# SPDX-License-Identifier: Apache-2.0
"""Rebuild the primary release in a separate subdirectory, using only the two-body parent and physics caches."""
from refine import *
import joint_geometry as jg
import polish_more as pm
from gate import verify
def rebuild():
    assert sha(files[0])=="7754806c4137cad9989f06ed378eb024d023f529af1055f5196e9eed2901102b"
    folder=HERE/'replay';folder.mkdir(exist_ok=True)
    records={}
    def save(name,q,w,o,t,one,meta):
        records[name]=(q,w,o,t,one,meta)
        np.savez(folder/(name+'.npz'),q=q,w=w,o=o,tree=t,one=one)
    jg.store_screen=save
    jg.geom_basis=jg.geom()
    state=setup(0,pairs(),7)
    jg.planned(state,29,7429)
    del state
    q,w,o,t,one,meta=records['j29']
    q,n=project_relax(q,w,t,meta['plans'],67)
    wf,of,one,ot,s=recover(q,w,o,t,meta['plans'],.057)
    meta.update(kappa=.057,n_edits=n,order1=ot,final=s)
    save('j29r57',q,wf,of,t,one,meta)
    pm.from_screen=lambda t:records[t]
    pm.store_screen=save
    pm.polish('j29r57')
    q,w,o,t,one,meta=records['j29r57f']
    dest=folder/'submission_lowccx_b63.npz'
    np.savez(dest,**materialize(np.vstack((one,q)),w,o,t))
    f=reference()
    for name in records:verify(str(folder/(name+'.npz')),f)
    verify(str(dest),f)
    actual=sha(dest)
    original=sha('submission_lowccx_b63.npz')
    match=actual==original
    rec=dict(actual=actual,original=original,byte_identical=match,stats=stats())
    print(encode(rec),flush=True);dump(folder/'rebuild.json',rec)
    assert match
if __name__=="__main__":rebuild()