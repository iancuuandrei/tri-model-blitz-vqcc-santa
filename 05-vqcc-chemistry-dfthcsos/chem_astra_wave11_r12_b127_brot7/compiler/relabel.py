# SPDX-License-Identifier: Apache-2.0
"""Fresh matching in the sign-invariant LSBs. Changes only dead words and row order."""
from arrange import search,groups,positions,labels
from loader import np,deadmask,decode
def reindex(z):
    q=z['angle_words'];E=z['tree_edges'];dead=deadmask(q,E)
    for ks in ((8,10,12),(7,9,11),(7,10,12),(6,9,11)):
        sol=search(z,ks,25000)
        if not sol[0]:break
    else:raise ValueError('incomplete matching')
    _,masks,req,counts,order=sol
    orig=q[order];w=orig.copy();free=dead[order]
    config=list(zip(ks,masks))
    f,m=labels(w,free,config)
    assert not np.any((f^req)&m)
    for j,(k,mask) in enumerate(config):
        c=positions(k,mask)
        rows=np.flatnonzero(((f^req)>>j)&1)
        cols=np.array(c)[free[rows][:,c].argmax(axis=1)]
        assert free[rows,cols].all()
        w[rows,cols]^=1
    assert np.array_equal(labels(w,free,config)[0],req)
    assert not np.any((w!=orig)&~free) and np.array_equal(deadmask(w,E),free)
    diff=float(np.max(abs(decode(w,E)-decode(orig,E))))
    assert diff<1.e-13
    z['angle_words']=w
    for s,e in groups(z):assert np.array_equal(np.sort(order[s:e]),np.arange(s,e))
    for k in ('U','W'):
        t=z[k];z[k]=t.reshape(-1,t.shape[-1])[order[76:]-76].reshape(t.shape)
    return dict(checks=config,changed_dead=int((w!=orig).sum()),moved=int(np.count_nonzero(order!=np.arange(len(order)))),max_change=diff)
