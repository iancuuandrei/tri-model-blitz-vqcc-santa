# SPDX-License-Identifier: Apache-2.0
"""CPU restart from a completed pre-snap table, without repeating any locking."""
from chemistry import *
from gauge import grid
from snap132 import _build_Y,snap_h2i_manifold
import coupled as co,ranks
def finish(key):
    raw=Chemistry()
    with np.load(ROOT/'waves'/f'{key}.npz') as z:
        old=z['x'];stop=int(min(z['locked']))*5
    with np.load(ROOT/'runs'/f'{key}_pre.npz') as z:
        q=z['angle_words'];e=z['tree_edges'];w=z['W'];u=z['U'];o=z['H2_I']-w.sum(1)
    raw.e=e
    Y=tensor(u,w)
    err=float(np.max(abs(_build_Y(u,w)-Y)))
    assert err<1.e-12
    snaps=[]
    for k in range(3):
        o,info=snap_h2i_manifold(co.decode(q[:N],e),u,w,o,raw.base,raw.g0,gap_target=3.91491205,delta_lambda_budget=.005,max_iter=100)
        print(info,flush=True)
        snaps.append(info)
        H=raw.base-full(o.ravel()@Y)
        if k==2:break
        alt,_,_=co.polish_one(H,q[:N],e,rounds=8,protected=np.arange(75)>=stop)
        if np.array_equal(alt,q[:N]):break
        q[:N]=alt
    assert np.array_equal(q[:,stop:],grid(old[:,stop:]))
    dst=ROOT/'exports'/f'{key}.npz'
    co.store(raw,q,w,o,dst)
    M=np.load(ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'M.npy',mmap_mode='r')
    e2=1000*np.linalg.norm(Y.T@Y-M)
    m,_=co.summary(raw,Y,w,o,co.decode(q[:N],e))
    report=dict(snaps=snaps,ranks=ranks.audit(q)['M16'],sha256=sha(dst),e1=m.pop('e1_mHa'),e2=e2,**m,restart='pre-snap',packed_check=err,rss=peak())
    save(ROOT/'receipts'/f'{key}_snap.json',report)
    print(report,flush=True)
if __name__=='__main__':finish(sys.argv[1])

