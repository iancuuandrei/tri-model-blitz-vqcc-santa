# SPDX-License-Identifier: Apache-2.0
# CPU comparison for #157, adapted from the Apache #149 host lock.
import guard157 as guard
from hostlock149 import fwd,back,co,re,table
from chemistry import *
from scipy.optimize import minimize
import grids
from schur_fast import schur_numpy
def lock(tag,stages=35,steps=17):
    name,stride,mid=grids.spec(tag)
    mid=mid[76:]
    source=ROOT/'runs/continuous/15_95_29_high.npz' if tag=='dense15' else ROOT/'inputs/continuous'/(name+'.npz')
    with np.load(source) as z:u,w=z['U'],z['W']
    e=np.load('inputs/CPU15.npz')['tree_edges'] if tag=='dense15' else np.load('inputs/'+{'11_127_35':'tree_stiffpack','11_127_37':'tree_stiffpack_37','12_111_35':'tree12'}[name]+'.npy')
    raw=re.rawmodel(e)
    r,b,c=w.shape
    step=np.pi/64
    t=step*(grids.chart(u.reshape(-1,N),e,mid[:,:5]//64)[0]+mid)
    active=np.ones_like(t,bool)
    checkpoint=ROOT/'work'/('hybrid_'+tag+'.npz')
    first=1
    dither=np.zeros_like(mid)
    if checkpoint.exists():
        with np.load(checkpoint) as z:t,w,active,first,dither=z['theta'],z['w'],z['active'],int(z['stage'])+1,z['dither']
    else:
        with np.load('work/dense15_stage103.npz') as z:
            assert int(z['stage'])==103
            t,w,active=z['theta'],z['w'],z['active']
            assert (~active).sum()==213 and np.array_equal(e,z['edges'])
    target=raw.M+raw.tilt*np.outer(raw.d,raw.d)
    counts=np.rint(np.geomspace(213,t.size,stages+1)[1:]).astype(int)
    scale=SCALE.astype('f')
    sym=np.empty((76,76),int);sym[I,J]=sym[J,I]=np.arange(D)
    for j in range(first,stages+1):
        if int(guard.smi())==0 or Path('halt.cpu').exists():return
        U,amp,cs,sn=fwd(t,e)
        V=U.reshape(r,b,N)
        k=(V@tr(V))**2
        l,A=np.linalg.eigh(k);G=tr(w)@k@w;d,B=np.linalg.eigh(G)
        strength=((w@G)*w).sum(2).reshape(-1,1)
        h=strength*amp**2
        a=np.broadcast_to(np.eye(N),(len(t),N,N)).copy()
        Jt=np.empty((len(t),75,N))
        for kk in range(74,-1,-1):
            pa,ch=e[kk]
            Jt[:,kk]=(cs[:,kk,None]*a[:,ch]-sn[:,kk,None]*a[:,pa])*amp[:,kk,None]
            a[:,pa]=cs[:,kk,None]*a[:,pa]+sn[:,kk,None]*a[:,ch]
        H=schur_numpy(V,w,Jt.reshape(r,b,75,N)).reshape(-1,75).clip(min=0)
        del a,Jt
        x=t/step-mid
        rr=np.arange(stride.max())[:,None,None]%stride
        for start in range(-12,len(t),16):
            sl=slice(max(0,start),start+16)
            opts=stride*np.clip(np.rint((x[sl]-rr)/stride),-32/stride,32/stride-1)+rr
            cost=(x[sl]-opts)**2*H[sl]
            cost[(~active[sl])&(dither[sl]!=rr)]=np.inf
            dither[sl]=cost.sum(1).argmin(0)%stride
        priority=H.copy()
        priority[~active]=-1.
        more=counts[j-1]-np.count_nonzero(~active)
        idx=np.argpartition(priority.ravel(),-more)[-more:]
        y=tensor(V,w)
        g=(w@(y@(y.T@y-raw.M)).reshape(r,c,D)).reshape(-1,D)/SCALE
        gu=np.empty_like(U)
        for ii in range(0,len(t),100):
            sl=slice(ii,ii+100)
            gu[sl]=8*(g[sl][:,sym]@U[sl,:,None])[:,:,0]
        grad=back(gu,amp,cs,sn,e)
        def trial(a):
            grid=np.where(stride==1,a,np.clip(a,-32/stride,32/stride-1))*stride+dither
            delta=(grid-x)*step
            return (grid+mid)*step,delta*(grad+H*delta)
        q=(x-dither)/stride
        lo,fl=trial(np.floor(q));hi,fh=trial(np.ceil(q))
        active.ravel()[idx]=False
        t.ravel()[idx]=np.where(fl<=fh,lo,hi).ravel()[idx]
        del g,gu,grad,y
        it=np.flatnonzero(active)
        t0=t.copy()
        q0=fwd(t,e)[0]
        p0=q0[:,I]*q0[:,J]*SCALE
        y0=(tr(w)@p0.reshape(r,b,D)).reshape(-1,D)
        e0=y0.T@y0-target
        sc=np.sqrt(.5/np.maximum(h.ravel()[it],1e-8*np.max(h)))
        sw=1/np.sqrt(np.maximum(0,l[:,:,None]*d[:,None,:])+.00065)
        guide=.25*min(.15,max(.001,.008*(counts[j-1]/t.size/.02)**.74))*H*(H/(H+max(1e-20,priority.ravel()[idx].min())))**2*active
        W=w.copy()
        Y=y0.astype('f');E=e0.astype('f');P=p0.astype('f').reshape(r,b,D)
        del e0,p0,y0
        def decode(z):
            t=t0.copy();t.ravel()[it]+=z[:len(it)]*sc
            w=W+A@(z[len(it):].reshape(W.shape)*sw)@tr(B)
            return t,w
        def fg(z):
            T,w1=decode(z)
            u,amp,cs,sn=fwd(T,e)
            a=(u-q0).astype('f');v=((u+q0)*.5).astype('f')
            dp=((a[:,I]*v[:,J]+a[:,J]*v[:,I])*scale).reshape(r,b,D)
            proj=P+dp
            dy=(tr((w1-W).astype('f'))@proj+tr(W.astype('f'))@dp).reshape(-1,D)
            delta=dy.T@(Y+.5*dy)
            err=(delta+delta.T)+E
            gy=((Y+dy)@err).reshape(r,c,D)
            gw=(proj@tr(gy)).astype(float)
            z0=(w1.astype('f')@gy).reshape(-1,D)/scale
            gu=np.empty_like(u)
            for i in range(0,len(u),120):
                sl=slice(i,i+120)
                gu[sl]=2*(z0[sl][:,sym]@u[sl,:,None])[:,:,0]
            soft=np.hypot(w1,1e-4);m=soft.sum(1);ss=w1.sum(1)
            tax=.5*((m-ss)*(m+ss)).sum()
            gw+=5e-7*(m[:,None]*w1/soft-ss[:,None])
            val=.25*np.sum(err**2,dtype=float)+5e-7*tax+(guide*(stride*np.sin((64*T-np.pi*dither)/stride))**2).sum()/4096
            gt=back(gu,amp,cs,sn,e)+guide*stride*np.sin((128*T-2*np.pi*dither)/stride)/64
            return val*1e6,np.r_[gt.ravel()[it]*sc,((tr(A)@gw@B)*sw).ravel()]*1e6
        res=minimize(fg,np.zeros(len(it)+w.size),jac=True,method='L-BFGS-B',options=dict(maxiter=steps if j<stages else steps*3,ftol=1e-12,maxls=15,maxcor=9))
        t,w=decode(res.x)
        y=tensor(fwd(t,e)[0].reshape(r,b,N),w)
        log('hostlock',shape='hybrid_'+tag,j=j,locked=int(counts[j-1]),error=float(1000*np.linalg.norm(y.T@y-raw.M)),n=res.nit)

        guard.atomic(checkpoint,theta=t,w=w,active=active,edges=e,stage=j,dither=dither)
    assert not active.any()
    grid=grids.endpoint(t,e,tag)
    guard.atomic('work/hybrid_'+tag+'_h2.npz',q=grid,w=w,edges=e)
if __name__=='__main__':
    guard.pin()
    tag=sys.argv[1]
    lock(tag,*(map(int,sys.argv[2:])))


