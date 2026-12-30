# SPDX-License-Identifier: Apache-2.0
"""Fully release B0..B12. B12 is the root of the three-word legal component.
The two XORs are enforced as each root coordinate hardens. Prior to that point
the relaxation has fixed B13/B14 and no feasible-word claim is made.
"""
from train92 import *
def run65(log,raw,native,name,waves):
    src=HERE/'prep'/name
    m=json.loads((src/'meta.json').read_text())
    assert digest(src/'seed.npz')==m['seed_sha256']
    z=dict(np.load(src/'seed.npz'))
    u,w,e,q=z['u'],z['w'],z['e'],z['q'].copy()
    r,b,c=w.shape;apex.B=b
    eng=Engine(raw,np.arange(r*b).reshape(r,b),e,c,native,log)
    eng.replay_radius2=.0016
    a=closechart(u,e,z['baseq'][76:])
    mask=np.zeros(a.shape,bool)
    a,w,k=eng.solve(a,w,24,'continuous',locked=mask,check=True)
    mask[:,65:]=True
    a[:,65:]=q[76:,65:]*STEP
    assert not mask[:,:65].any()
    log('free_prefix',stage=True,unlocked=int(np.sum(~mask)),prefix_columns=65,guide_entries_pinned=0)
    a,w,k=eng.solve(a,w,180,'coupled',locked=mask)
    a,w,k=eng.solve(a,w,160,'free',locked=mask)
    # One legalization per lane on its turn in the full 65-column SHL order.
    h=z['H'][76:,:65]
    order=np.argsort(-h.ravel(),kind='stable')
    prefix=np.zeros_like(h,bool)
    src=q[76:,60:].reshape(-1,3,5)
    delta=src[:,1:]^src[:,:-1]
    hard=0
    for j in range(waves):
        count=round(h.size*((j+1)/waves)**2.5)
        prefix.ravel()[order[:count]]=True
        rows,lanes=np.nonzero(prefix[:,60:]&~mask[:,60:65])
        if len(rows):
            col=60+lanes[:,None]+5*np.arange(3)
            t=a[rows[:,None],col]/STEP
            weights=z['H'][76:][rows[:,None],col]
            original=q[76:][rows[:,None],col]
            v=bank.physical(original[:,:,None]^np.arange(64,dtype=np.uint8),original[:,:,None])
            prices=(weights[:,:,None]*(((v-t[:,:,None]+64)%128)-64)**2).sum(1)
            opt=np.take_along_axis(v,prices.argmin(1)[:,None,None],axis=2)[:,:,0]
            a[rows[:,None],col]=opt*STEP
            q[76:][rows[:,None],col]=opt
            hard+=len(rows)
        mask[:,:65]=prefix
        a[mask]=np.rint(a[mask]/STEP)*STEP
        a,w,k=eng.solve(a,w,22 if j<waves-1 else 140,'harden',locked=mask)
    assert mask.all() and hard==len(u)*5 and np.array_equal(words(a[:,60:]),q[76:,60:])
    assert np.array_equal(delta,src[:,1:]^src[:,:-1])
    # One exact common-XOR proposal after all roots are legal, preserving both locks.
    a,moved,gain=adjust(eng,a,w,q,m)
    q[76:]=words(a)
    assert np.array_equal(delta,src[:,1:]^src[:,:-1])
    log('closed',stage=True,roots_hardened=hard,last_ste_edits=moved,actual_steps=eng.accepted)
    path=log.path/'grid.npz'
    np.savez(path,q=q,e=e,w=w,o=z['go'])
    return dict(name=name,keep=0.,waves=waves,free_columns=65,unpinned_entries=int(h.size),roots_hardened=hard,
        suffix_deltas_retained=True,seed_sha256=m['seed_sha256'],accepted=eng.accepted,evals=eng.calls,
        grid_sha256=digest(path))
if __name__=='__main__':job(sys.argv[1],run65,sys.argv[1],int(sys.argv[2]))
