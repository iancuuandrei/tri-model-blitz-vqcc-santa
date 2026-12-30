# SPDX-License-Identifier: Apache-2.0
"""Verify the radius-sign symmetry and evaluate its effect on compression.

Fix the root sign. The other 74 incoming signs are independent per address.
Changing a dead angle is permitted only at exactly zero incoming magnitude.
"""
from tensor import *
from chem import step,decode
from gauges import ranks
def children(edges):
    following=[-1]*76
    ret=[None]*75
    for j in reversed(range(75)):
        u,v=edges[j]
        ret[j]=following[u],following[v]
        following[u]=j
    assert following[0]==0 and sorted(i for p in ret for i in p if i>=0)==list(range(1,75))
    return np.array(ret)
def signed(w,e,s):
    assert not np.any(s[:,0])
    kids=children(e)
    sigma=np.concatenate((s,np.zeros_like(s[:,:1])),axis=1)
    minus_cos=s^sigma[:,kids[:,0]]
    minus_sin=s^sigma[:,kids[:,1]]
    # Negating sine alone reflects the angle about zero. Negating cosine
    # reflects about pi/2. Their composition adds pi.
    return (np.where(minus_cos^minus_sin,-w,w)+64*minus_cos)%128
def run():
    data=np.load('inherited/guarded.npz')
    w=data['angle_words'];e=data['tree_edges'];u=decode(w*step,e)
    dm=deadmask(w,e)
    # Exhaust the local truth table including the four exact axis angles.
    t=np.arange(128,dtype=np.int64)
    maxtrig=0.
    for a in range(2):
        for b in range(2):
            h=(((-1)**(a^b))*t+64*b)%128
            maxtrig=max(maxtrig,np.max(abs(np.cos(step*h)-(-1)**b*np.cos(step*t))),np.max(abs(np.sin(step*h)-(-1)**a*np.sin(step*t))))
    assert maxtrig<1e-14
    r=ranks(w)
    result=dict(angles=w.size,internal_sign_bits_per_row=74,local_cases=4*128,max_abs_trig=float(maxtrig),baseline=r,zero_amplitude_positions=int(dm.sum()))
    candidates=[]
    rng=np.random.default_rng(4519)
    for it in range(74+12):
        s=np.zeros(w.shape,dtype=np.int64)
        if it<74:s[:,it+1]=1
        else:s[:,1:]=rng.integers(2,size=(len(w),74))
        y=signed(w,e,s)
        err=float(np.max(abs(decode(step*y,e)-u)))
        assert err<1e-13
        rr=ranks(y)
        candidates.append(dict(trial=it,changed=int((w!=y).sum()),max_abs_error=err,rank=rr,total=sum(rr)))
    result.update(best_rank=min(c['total'] for c in candidates),trials=candidates,
                  max_abs_error=max(c['max_abs_error'] for c in candidates))
    dead=[]
    for path in ('inherited/seed/plans/factor.npz','inherited/plans/factor.npz','own/factor.npz'):
        z=np.load(path);y=z['angle_words']
        assert all(np.array_equal(z[a],data[a]) for a in data.files if a!='angle_words')
        assert not np.any((w!=y)&~dm)
        err=float(np.max(abs(decode(step*y,e)-u)))
        assert err<1e-13
        dead.append(dict(table=path,changed=int((w!=y).sum()),live_changes=0,max_abs_error=err,ranks=ranks(y)))
    result.update(dead_word_candidates=dead)
    print('gauge trials',len(candidates),'original',sum(r),'best',result['best_rank'],'max deviation',result['max_abs_error'])
    print('dead words',dead)
    Path('gauge.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':run()
