# SPDX-License-Identifier: Apache-2.0
"""Minimize Lambda with copy rotations that leave both the two-body fit and h1 invariant."""
from block import *
def rotate(u,w,o,sweeps=6):
    r,b,c=w.shape
    x=np.concatenate((w,(o+w.sum(1))[:,None,:]),axis=1).transpose(0,2,1).copy()
    def cost(x): return float(.25*np.square(abs(x).sum(2)).sum())
    history=[cost(x)]
    # Edge coloring of the complete copy graph. Test every angle that zeros
    # a row in either column (the two columns may be exchanged).
    n=c+c%2
    for _ in range(sweeps):
        order=list(range(n))
        for epoch in range(n-1):
            pairs=np.array([(i,j) for i,j in zip(order[:n//2],reversed(order[n//2:])) if max(i,j)<c])
            ii,jj=pairs.T
            a=x[:,ii].reshape(-1,b+1)
            z=x[:,jj].reshape(-1,b+1)
            base=abs(a).sum(1)**2+abs(z).sum(1)**2
            for k in range(0,len(a),48):
                sl=slice(k,k+48)
                y,f=a[sl],z[sl]
                norm=np.sqrt(y*y+f*f)
                ca=y/norm.clip(1e-24)
                sn=f/norm.clip(1e-24)
                trial=np.abs(ca[:,:,None]*y[:,None,:]+sn[:,:,None]*f[:,None,:]).sum(2)**2
                trial+=np.abs(ca[:,:,None]*f[:,None,:]-sn[:,:,None]*y[:,None,:]).sum(2)**2
                trial[norm<1e-20]=np.inf
                row=np.arange(len(y))
                choice=trial.argmin(1)
                take=trial[row,choice]<base[sl]
                p=np.where(take,ca[row,choice],1)[:,None]
                q=np.where(take,sn[row,choice],0)[:,None]
                a[sl],z[sl]=p*y+q*f,p*f-q*y
            x[:,ii]=a.reshape(r,-1,b+1)
            x[:,jj]=z.reshape(r,-1,b+1)
            order=[order[0],order[-1],*order[1:-1]]
        history.append(cost(x))
        if history[-2]-history[-1]<1e-7: break
    assert np.diff(history).max()<=1e-10
    w1=t(x[:,:,:b]).copy()
    return w1,x[:,:,b]-w1.sum(1),history
def check(file):
    with np.load(file) as z:
        u,w,o=z['U'],z['W'],z['H2_I']
        assert z.files==['U','W','H2_I','H1_I','Hsym_lower']
        assert all(z[k].dtype==np.float64 and np.isfinite(z[k]).all() for k in z.files)
        with np.load(V/'FeMoCo76o113e.fixed_shifts.npz') as f:
            assert all(np.array_equal(z[k].ravel(),f[k].ravel()) for k in ('H1_I','Hsym_lower'))
    assert np.abs(np.linalg.norm(u,axis=2)-1).max()<2e-12
    # Independent route using official X reconstruction and tile-wise tensor subtraction.
    r,b,c=w.shape
    y=np.empty((r,c,D))
    for k in range(r):
        y[k]=pack(dm.reconstruct_x(u[k:k+1],w[k:k+1])[0])
    y=y.reshape(-1,D)
    m=matrix()
    ss=0
    for k in range(0,D,80):
        q=y.T@y[:,k:k+80]-m[:,k:k+80]
        ss+=np.vdot(q,q)
    del m
    h=h0-full(o.ravel()@y)
    val,U=np.linalg.eigh(h)
    e1=np.linalg.norm(h-(U*val)@U.T)
    lam=abs(val).sum()+dm.lambda_h2(w,o)
    g=g0+abs(val).sum()-val.sum()+np.square(o).sum()/2
    return dict(E_gap=float(g),Lambda=float(lam),lambda_eff=sqrt(g*(2*lam-g)),e_c_mHa=1000*sqrt(ss),e1_Ha=float(e1))
def export(keys):
    from sub200_atlas import row
    out=[]
    for key in keys:
        src=Path('tuned')/key
        meta=json.loads(src.with_suffix('.json').read_text())
        with np.load(src.with_suffix('.npz')) as z:
            u,w,o=z['U'],z['W'],z['H2_I']
        wc,oc,trace=rotate(u,w,o)
        info=write_seed(key,u,wc,oc)
        read=check(info['file'])
        assert abs(read['e_c_mHa']-meta['corrected']['e_c_mHa'])<1e-7
        assert abs(read['E_gap']-3.914912)<1e-8
        assert read['lambda_eff']<meta['corrected']['lambda_eff']+1e-10
        info.update(shape=meta['shape'],replay=read,lambda2_trace=trace,peak_RSS=peak(),
                    resources=[row(*w.shape,j,read['lambda_eff']) for j in range(1,7)])
        print(key,read,trace,peak(),flush=True)
        out.append(info)
        save('seeds_sub200/replay.json',out)
if __name__=='__main__': export(sys.argv[1:])
