# SPDX-License-Identifier: Apache-2.0
"""Residual Ritz clustering in the spectral basis and CPU joint orbital/copy optimization."""
from transfer import *
import gc
def ritz(u,w,r,c):
    # Positive Ritz pairs of the *post-compression residual*, including cross terms.
    v=np.load('modes.npy',mmap_mode='r')
    y=ymat(u,w)
    a=v@y.T
    del y
    val,vec=np.linalg.eigh(np.diag(eig[:len(v)])-a@a.T)
    e=val[::-1][:r*c]
    assert min(e)>0
    z=vec.T[::-1][:r*c]@v
    uu,ww,rec=frame(z,e,r,w.shape[1],c)
    rec.update(ritz=e.tolist(),positive_residual_mHa=1000*np.linalg.norm(e))
    return uu,ww,rec
def init(r,b,c):
    key=f'{r}_{b}_{c}'
    if (r,b,c)==(18,63,26):
        source0=Path('hybrid')/key
        meta=json.loads(source0.with_suffix('.json').read_text())
        with np.load(source0.with_suffix('.npz')) as file:
            return file['U'],file['raw'],dict(shape=[r,b,c],origin=meta['origin'],selected=meta['selected'],first=meta['uniform'])
    # Additional B=63 and B=47 blocks come from the Ritz span after rank reduction.
    if b==63 and r>=24:
        name='24_63_22'
        f=P/'checkpoints'/(name+'.npz')
        meta=json.loads(f.with_suffix('.json').read_text())
        assert sha(f)==meta['sha256']
        with np.load(f) as z: u,w=unit(z['U']),z['W']
        src=dict(source='105/'+name,sha256=meta['sha256'])
    else:
        u,w,src=source(r,b)
    n=len(u)
    assert r>=n
    rec=dict(shape=[r,b,c],origin=src)
    a=Blocks(u)
    x=a.x(w)
    z,rec['first']=a.solve(x,[c]*n,20)
    # Orthogonal alignment to dominant input columns.
    import scipy.linalg as la
    ref=np.stack([m[:,la.qr(m,pivoting=True,mode='economic')[2][:c]] for m in x])
    w=a.weights(align(z,ref))
    del a
    if r>n:
        ue,we,rec['clusters']=ritz(u,w,r-n,c)
        u=np.concatenate((u,ue))
        w=np.concatenate((w,we))
        a=Blocks(u)
        x=a.x(w)
        z,rec['enriched']=a.solve(x,[c]*r,14)
        w=a.weights(align(z,x))
        del a
    return u,w,rec
def optimize(u,w,count):
    r,b,c=w.shape
    # Block inverse square roots of approximate tangent normal matrices.
    y=ymat(u,w).reshape(r,c,D)
    h=y@t(y)
    del y
    gram=u@t(u)
    def white(h,reg):
        return np.linalg.inv(np.linalg.cholesky(h+reg*np.eye(h.shape[-1])))
    hu=white(2*(w@h@t(w))*gram,3.e-5)
    hw=white(gram**2,1.e-4)
    hh=white(h,2.e-4)
    def unpack(x):
        return u+t(hu)@x[:u.size].reshape(u.shape), w+t(hw)@x[u.size:].reshape(w.shape)@hh
    m=matrix()
    def evalfg(x):
        a,bw=unpack(x)
        norms=np.linalg.norm(a,axis=2,keepdims=True)
        a/=norms
        y=ymat(a,bw)
        inner=y@y.T
        # Exact Frobenius value and its gradient. Use small slices to limit scratch.
        g=np.empty_like(y)
        for k in range(0,len(y),160):
            g[k:k+160]=y[k:k+160]@m
        loss=(norm2+np.vdot(inner,inner)-2*np.vdot(y,g))*.25
        for k in range(0,len(y),160):
            g[k:k+160]=inner[k:k+160]@y-g[k:k+160]
        del y,inner
        g=g.reshape(r,c,D)
        du,dw=np.empty_like(a),np.empty_like(bw)
        for k in range(r):
            dw[k]=atoms(a[k])@g[k].T
            du[k]=2*np.einsum('bij,bj->bi',full(bw[k]@g[k]),a[k])
        du=(du-a*(a*du).sum(-1,keepdims=True))/norms
        return float(loss),np.r_[(hu@du).ravel(),(hw@dw@t(hh)).ravel()]
    x=np.zeros(u.size+w.size)
    f,g=evalfg(x)
    history=[1000*sqrt(4*f)]
    pairs=[]
    calls=1
    for it in range(count):
        q=g.copy()
        alpha=[]
        for a,b0,rho in reversed(pairs):
            val=rho*(a@q)
            q-=val*b0
            alpha.append(val)
        if pairs:
            s,d,rho=pairs[-1]
            q*=1/(rho*(d@d))
        else:
            q*=.075
        for (s,d,rho),aa in zip(pairs,reversed(alpha)):
            q+=s*(aa-rho*(d@q))
        slope=g@q
        assert slope>0
        step=1.
        for _ in range(14):
            z=x-step*q
            f2,g2=evalfg(z)
            calls+=1
            if f2<f-1e-4*step*slope: break
            step*=.4
        else:break
        ds=z-x
        dg=g2-g
        if ds@dg>1e-20:
            pairs.append((ds,dg,1/(ds@dg)))
            if len(pairs)>9: pairs.pop(0)
        x,f,g=z,f2,g2
        history.append(1000*sqrt(4*f))
    a,bw=unpack(x)
    return unit(a),bw,dict(calls=calls,trace=history)
def polish(shape,count,folder='tuned'):
    start=time.monotonic()
    key='%d_%d_%d'%shape
    out=Path(folder)
    out.mkdir(exist_ok=True)
    if (out/(key+'.json')).exists():return
    u,w,rec=init(*shape)
    print(key,'initial',rec.get('enriched',rec['first']),time.monotonic()-start,peak(),flush=True)
    u,w,rec['optimization']=optimize(u,w,count)
    print(key,'joint',rec['optimization']['trace'][::10],peak(),time.monotonic()-start,flush=True)
    wc,o,rec['corrected']=correct(u,w,640)
    rec['resources']=row(*shape,lam=rec['corrected']['lambda_eff'])
    np.savez(out/(key+'.npz'),U=u,W=wc,H2_I=o,raw=w)
    rec.update(peak_RSS=peak(),seconds=time.monotonic()-start)
    save(out/(key+'.json'),rec)
    print(key,rec['corrected'],rec['seconds'],peak(),flush=True)
    gc.collect()
if __name__=='__main__':
    for s in [(26,63,20),(16,95,26),(30,47,20),(30,47,16),(24,63,20),(15,95,26),(28,47,22),(22,63,24),(32,47,19),(34,47,18)]:
        polish(s,60 if s in [(26,63,20),(16,95,26),(24,63,20)] else 36)
    polish((18,63,26),60)
