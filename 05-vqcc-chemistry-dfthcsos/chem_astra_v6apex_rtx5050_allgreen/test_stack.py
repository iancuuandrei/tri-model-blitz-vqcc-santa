# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual chemistry and rank pipeline on an intentionally coarse non-release."""
import sys,json
import numpy as np
from physics import Raw,HERE,angles,words,gauge,decode,unpack,Checks,digest,layout,savejson
from endgame import LogCPU,SimpleNamespace
from grouped import prices1,y_of
from transition import derivatives
from cotrain import row_refine,refine
from orientation import planted_shift,canonical
from topology import order_tree
from certify import ledger
from schedule import price_file
import chain,states
def test(name,tag):
    folder=HERE/'runs'/name/'continuous'
    z=states.read(folder/'phase1')
    w=z['w'];tree=z['edges']
    q=gauge(words(angles(z['u'],tree)),tree)[0]
    raw=Raw();raw.dual()
    u=decode(q,tree)
    chains=chain.make_book(12,637)
    order,_=order_tree(u,w,tree,chains,637)
    q=q[:,order].copy();tree=tree[order]
    u,y,e,g,h=derivatives(raw,q,w,tree)
    del e
    o,_=raw.offsets(y,w)
    H=raw.base-unpack(o.ravel()@y)
    one=gauge(words(angles(np.linalg.eigh(H)[1].T,tree)),tree)[0]
    g1,h1=prices1(one,H,tree)
    log=LogCPU(HERE/'tests'/tag)
    x,w,meta=chain.design(np.vstack((one,q)),np.vstack((g1,g)),np.vstack((h1,h)),tree,w,chains,637,rounds=2,tries=1,log=log)
    x[76:]=refine(raw,x[76:],w,tree,meta,log,rounds=2)
    x[:76],_,_=row_refine(x[:76],H,tree,meta,rounds=2)
    off=planted_shift(len(x))
    q=canonical(x,tree,off)
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=layout(*w.shape[:2]),edges=tree,log=log,checks=reader)
        rec=reader.trial(eng,'example',q[76:],w,q[:76],o)
    path=log.path/'candidates'/'example'/'candidate.npz'
    meta.update(sha256=digest(path))
    out,_=ledger(path,rec,meta)
    assert len(out['followers'])==12
    log('non_release_test',widths=out['post_sign_m16'],cpu=rec['process'])
    sch=price_file(path,limit=4)
    savejson(log.path/'count_test.json',sch)
    assert 'torch' not in sys.modules
if __name__=='__main__':test(*sys.argv[1:])
