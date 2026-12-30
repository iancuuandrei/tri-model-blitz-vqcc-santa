# SPDX-License-Identifier: Apache-2.0
"""Exact independent B14 allocation over any five terminal splits, then matched #156 W schedule."""
from strike import *
from refit import optimize_fit
from raw156 import raw_check
def leaves(name):
    z=source(name);f=z['f'];car=z['car'];mid=z['mid'];ed=z['ed']
    C=setup_cost(z['x'],z['h']).min(3).sum(2)
    # A terminal split's signed tick does not depend on the target lane.
    _,kids=dag(ed)
    valid=[i for i in range(75) if not kids[i]]
    state={(0,0):(0.,[])}
    for k in valid:
        nxt=state.copy()
        for (n,t),(cost,path) in state.items():
            if n==5:continue
            for d in range(min(7,11-t)):
                key=(n+1,t+d);v=cost+C[k,d]
                if key not in nxt or v<nxt[key][0]:nxt[key]=(v,path+[(d,k)])
        state=nxt
    value,path=state[5,10]
    bits,ids=zip(*sorted(path));p=np.r_[np.zeros(70,int),bits]
    o=np.array([i for i in range(75) if i not in ids]+list(ids))
    x,h,proof=reorder(z,o);ed=ed[o]
    assert np.array_equal(x[:,-5:],z['x'][:,ids])
    H,t=optimal(x,h,p)
    assert abs((h*(x-t)**2).sum()-value)<1e-10
    q=((t+mid)%128).astype('u1')
    W,off,S,beta,base=basis(f);off=off.reshape(len(W),-1)
    rm=types.SimpleNamespace(e=ed,base=base,g0=float(ref.UPPER_ENERGY-raw['core']+113*beta),M=BlockTarget())
    one_locked(q,base-mat(off.ravel()@co.tensor(decode156(q[76:],ed),W)),ed,p,False,car,mid)
    # Same 80+320 W and 18+48 offset budget as #156.
    snap=dict(f,angle_words=q,tree_edges=ed,U=decode156(q[76:],ed).reshape(*W.shape[:2],76))
    print(name,'leaf selection',bits,ids,value*1e6*STEP156**2,flush=True)
    warm,first=optimize_fit(snap,80,18)
    fit,second=optimize_fit(warm,320,48)
    print(name,'matched',second['post'],flush=True)
    meta=dict(proof=proof,p=p,eligible=valid,actual_schur_mHa2=value*1e6*STEP156**2,first=first,second=second)
    output=Path('leaf')/name
    np.savez(str(output)+'_matched.npz',**fit)
    W=fit['W'];o=fit['H2_I']-W.sum(1)
    q,o,one=one_fit(rm,q,W,o,p,False,car,mid,60)
    protected=q[:,p>0].copy()
    history=[]
    for it,alpha in [(100,.25),(110,1.0),(160,2.0)]:
        rep=repair(q,W,rm,p,250)
        Y=co.tensor(decode156(q[76:],ed),W)
        q[:76],r,loss=co.polish_one(base-mat(o.ravel()@Y),q[:76],ed,rounds=5,protected=p>0)
        o=co.absorb_one(rm,Y,W,o,r,cut=.0192)
        del Y
        W,o,inf=co.fit(rm,q,W,o,it,alpha,1e-8,.01965)
        assert np.array_equal(protected,q[:,p>0])
        check_planes(q,car,p,False)
        trial=dict(f,angle_words=q,tree_edges=ed,W=W,H2_I=o+W.sum(1),U=decode156(q[76:],ed).reshape(*W.shape[:2],76))
        post=evaluate(trial)
        history.append(dict(repair=rep,fit=inf,post=post))
        np.savez(str(output)+'_round'+str(len(history))+'.npz',**trial)
        print(name,alpha,post,flush=True)
    meta.update(one=one,rounds=history,peak=g.peak_rss_bytes())
    g.safe_dump_json(str(output)+'.json',meta)
if __name__=='__main__':
    Path('leaf').mkdir(exist_ok=True)
    for name in NAMES:
        if not Path('leaf/'+name+'.json').exists():leaves(name)
    raw_check.run(sorted(Path('leaf').glob('*.npz')))

