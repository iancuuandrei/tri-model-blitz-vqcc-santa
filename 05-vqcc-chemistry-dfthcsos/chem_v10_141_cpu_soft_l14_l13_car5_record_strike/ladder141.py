# SPDX-License-Identifier: Apache-2.0
from wave141 import *
from fixed141 import optimize
from upgrade141 import sidegroups, combine, apply, delta, protect
from shared_residue import _requirements
import wave141 as wave
from bound141 import probe,bound
def sparse(t):
    q,e,w,o=t
    car=np.zeros((len(q),5),'u1')
    car[84*16:89*16]=np.eye(5,dtype='u1').repeat(16,axis=0)
    return chart(q,e,car),e,w,o
def pairing(t,locks,k):
    # Optimize pairwise sensitivity of adjacent 5-lane blocks with legal
    # exchanges. All descendant and surviving-parent dependencies are retained.
    q,e,w,o=t
    if locks and k>=min(locks)-1:return t
    g,h=f.compute_exact_gh_cpu(*t)
    prior=_requirements(e)
    end=(min(locks)-1)*5 if locks else 75
    x=h.copy()
    x[:76]*=.05/x[:76].sum()
    x[76:]/=x[76:].sum()
    C=np.empty((75,75))
    for j in range(75):
        v=x[:,j,None]*x/(x[:,j,None]+x)
        C[j]=np.power(v,.74).sum(0)
    sel=np.arange(5*k-5,5*k)
    rng=np.random.default_rng(4130+k)
    best=np.arange(75)
    def score(p):
        return C[p[sel],p[sel+5]].sum()
    def ok(p):
        loc=np.argsort(p)
        return np.all(loc[prior[prior>=0]]<loc[prior>=0])
    now=best.copy();val=low=score(now)
    for it in range(6400):
        i=int(rng.integers(5*k-5,5*k+5)) if it%3 else int(rng.integers(end))
        j=int(rng.integers(end));new=now.copy()
        new[i],new[j]=new[j],new[i]
        if not ok(new):continue
        loss=score(new)
        if loss<=val or rng.random()<np.exp((val-loss)/(.035*low*(1.-it/6401))):
            val=loss;now=new
            if val<low:best=now;low=val
    assert np.max(np.abs(f.decode(q[:,best],e[best])-f.decode(q,e)))<1e-12
    z=chart(q[:,best],e[best],parity(q[:,:5]))
    assert np.array_equal(z[:,end:],q[:,end:])
    return z,e[best],w,o
def attempt(t,gh,locks,k,m,L):
    q,e,w,o=t
    left,right=sidegroups(k,locks)
    if len(left)>1 and len(right)>1:
        tmp=proj(t,k,m,L,[],gh,False)[0]
        costs,cor=combine(q,*gh,left,right)
        q1=apply(q,left,right,(delta(tmp,k)^delta(q,k))&63,cor)
        pp=q1,e,w,o
    else:
        pp=proj(t,k,m,L,locks,gh,not locks)
    protect(q,pp[0],k,locks)
    return pp
def run(src,order,choices,rows):
    t=sparse(prepare(src))
    name=f'sparse{src}'
    prev={x['name']:x for x in rows}
    if name not in prev:
        assert log(name,t,rows,dict(parent=src,kind='sparse_car5'))
    t=load(root/'tables'/(name+'.npz'))
    locks=[]
    Z=probe(t)
    for k in order:
        branch=pairing(t,locks,k)
        gh=f.compute_exact_gh_cpu(*branch)
        for m,L in choices+([(16,12)] if k in (14,12,10) and src=='98' else []):
            key=f's{src}_B{k}_m{m}_L{L}'
            if key in prev:
                if prev[key]['official']['pass_all']:
                    t=load(root/'tables'/(key+'.npz'));name=key;locks.append(k);break
                if key+'_restore' in prev and prev[key+'_restore']['official']['pass_all']:
                    name=key+'_restore';t=load(root/'tables'/(name+'.npz'));locks.append(k);break
                continue
            pp=attempt(branch,gh,locks,k,m,L)
            spec=locks+[k]
            st=f.verify_structure(pp[0],spec)
            assert st[f'B{k}']['m']==m and st[f'B{k}']['L']==L
            direct=f.eval_exact_lowmem(*pp)
            print('projected',key,direct,flush=True)
            lb=bound(pp,Z) if direct['e2_mHa']>23 and k not in (14,12,10) else 0.
            if lb>20.01:
                ok=log(key,pp,rows,dict(parent=name,kind='span-screen',attempt=[k,m,L],locked=locks.copy(),projected=direct,structure=st,span_lb_mHa=lb))
                assert not ok
                continue
            tt,info=refit(pp,spec)
            protect(t[0],tt[0],k,locks)
            assert st==f.verify_structure(tt[0],spec)
            rec=dict(parent=name,kind='balanced',attempt=[k,m,L],locked=locks.copy(),projected=direct,structure=st)
            ok=log(key,tt,rows,dict(**rec,**info))
            v=rows[-1]['official']
            if not ok and v['error_2']<.02045 and v['error_1']<.029:
                tt,meta=optimize(tt,125,1.e-7,7,.01989)
                key+='_restore'
                ok=log(key,tt,rows,dict(**rec,continuation=meta))
            if ok:
                t=load(root/'tables'/(key+'.npz'));name=key;locks.append(k)
                break
if __name__=='__main__':
    wave.start=time.monotonic();wave.inp=rawinit();wave.jfile='ladder.json'
    rows=json.loads(Path(wave.jfile).read_text()) if Path(wave.jfile).exists() else []
    # Re-entry always restores the actual last passing parent on each track.
    order=[14,12,10,8,7,5,4,13,11,9,6,3]
    for upto in (1,3,12):
        run('98',order[:upto],[(16,13),(16,14),(20,14),(22,14)],rows)
        run('123',order[:min(upto,10)],[(20,14),(16,13),(22,14)],rows)

