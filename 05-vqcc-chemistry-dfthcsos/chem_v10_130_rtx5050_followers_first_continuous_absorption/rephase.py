# SPDX-License-Identifier: Apache-2.0
"""A/B control. Re-express the free prefix exactly before quoting paired prices."""
from absorb import *
def canonical_prefix(x,e,L):
    stop=5*min(L,default=15)
    assert sorted(L)==list(range(stop//5,15))
    # Decode the prefix without applying its locked descendants. Their action
    # is linear. Flipping the overall sign of a row preserves every projector.
    y=x.copy()
    y[:,stop:]=0.
    prefix=decode(y,e)
    y[:,:stop]=sr.chart(prefix,e)[0][:,:stop]
    y[:,stop:]=x[:,stop:]
    old=decode(x,e);new=decode(y,e)
    cos=np.sum(old*new,axis=1)
    delta=float(np.max(abs(old-np.sign(cos[:,None])*new)))
    assert delta<1.e-10 and np.array_equal(x[:,stop:],y[:,stop:])
    return y,dict(projector_sign_error=delta,changed_gauges=int((abs(x-y)>1.e-4).sum()))
def run_ab():
    p=Problem()
    for chain,fork,r in [('C5a','R5a',16),('C5b','R5b',12)]:
        for k in range(8):
            name=fork+'_k'+str(k)
            if (ROOT/'waves'/f'{name}.npz').exists():state,rec=load(name)
            elif k<2:
                state,rec=load(chain+'_k'+str(k))
                rec.update(shared_anchor=chain+'_k'+str(k))
                persist(name,state,rec)
            else:
                x,e,w,o,L,spec=state
                x,checks=canonical_prefix(x,e,L)
                log('canonical',name=name,**checks)
                wave(p,name,(x,e,w,o,L,spec),16-2*k,(r,12,True))
                state,rec=load(name)
            if rec['e_c']>21:break
if __name__=='__main__':
    try:run_ab()
    finally:done(t,'rephase')

