# SPDX-License-Identifier: Apache-2.0
"""CPU fallback for the new weighted tree. FP64 nonlinear checks,
FP32 projectors and residual increments during each reduced solve."""
import os,sys,ctypes as ct
os.environ['CUDA_VISIBLE_DEVICES']=''
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(715000000),4)
from chemistry import *
from scipy.optimize import minimize
import coupled as co
import recover as re
import table
def fwd(t,e):
    c,s=np.cos(t),np.sin(t)
    v=np.zeros((len(t),N));v[:,0]=1.
    amp=np.empty_like(t)
    for k,(a,b) in enumerate(e):
        amp[:,k]=v[:,a]
        v[:,a]=amp[:,k]*c[:,k]
        v[:,b]=amp[:,k]*s[:,k]
    return v,amp,c,s
def back(grad,amp,c,s,e):
    g=np.empty_like(amp)
    for k in reversed(range(75)):
        a,b=e[k]
        g[:,k]=amp[:,k]*(c[:,k]*grad[:,b]-s[:,k]*grad[:,a])
        grad[:,a]=grad[:,a]*c[:,k]+grad[:,b]*s[:,k]
    return g
def lock(shape,stages,steps):
    with np.load(ROOT/'inputs'/(shape+'.npz')) as z:u,w,e=z['U'],z['W'],z['tree_edges']
    raw=re.rawmodel(e)
    r,b,c=w.shape
    t=co.angles(u.reshape(-1,N),e)
    active=np.ones_like(t,bool)
    checkpoint=ROOT/'runs'/('host'+shape+'.npz')
    first=1
    if checkpoint.exists():
        with np.load(checkpoint) as z:t,w,active,first=z['theta'],z['w'],z['active'],int(z['stage'])+1
    target=raw.M+raw.tilt*np.outer(raw.d,raw.d)
    counts=np.rint(np.geomspace(80,t.size,stages)).astype(int)
    step=np.pi/64
    scale=SCALE.astype('f')
    sym=np.empty((76,76),int);sym[I,J]=sym[J,I]=np.arange(D)
    for j in range(first,stages+1):
        U,amp,_,_=fwd(t,e)
        V=U.reshape(r,b,N)
        k=(V@tr(V))**2
        l,A=np.linalg.eigh(k);G=tr(w)@k@w;d,B=np.linalg.eigh(G)
        strength=((w@G)*w).sum(2).reshape(-1,1)
        h=strength*amp**2
        x=t/step
        priority=h*(1.025-2*abs(x-np.rint(x)))**.67
        priority[~active]=-1.
        more=counts[j-1]-np.count_nonzero(~active)
        idx=np.argpartition(priority.ravel(),-more)[-more:]
        active.ravel()[idx]=False
        t[~active]=np.rint(x[~active])*step
        it=np.flatnonzero(active)
        t0=t.copy()
        q0=fwd(t,e)[0]
        p0=q0[:,I]*q0[:,J]*SCALE
        y0=(tr(w)@p0.reshape(r,b,D)).reshape(-1,D)
        e0=y0.T@y0-target
        sc=np.sqrt(.5/np.maximum(h.ravel()[it],1e-8*np.max(h)))
        sw=1/np.sqrt(np.maximum(0,l[:,:,None]*d[:,None,:])+.00065)
        guide=min(.078,max(.00045,.004*(counts[j-1]/t.size/.02)**.74))*h*(h/(h+max(1e-20,priority.ravel()[idx].min())))**3*active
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
            gw+=1e-6*(m[:,None]*w1/soft-ss[:,None])
            val=.25*np.sum(err**2,dtype=float)+1e-6*tax+(guide*np.sin(64*T)**2).sum()/4096
            gt=back(gu,amp,cs,sn,e)+guide*np.sin(128*T)/64
            return val*1e6,np.r_[gt.ravel()[it]*sc,((tr(A)@gw@B)*sw).ravel()]*1e6
        res=minimize(fg,np.zeros(len(it)+w.size),jac=True,method='L-BFGS-B',options=dict(maxiter=steps if j<stages else steps*3,ftol=1e-12,maxls=15,maxcor=9))
        t,w=decode(res.x)
        y=tensor(fwd(t,e)[0].reshape(r,b,N),w)
        log('hostlock',shape=shape,j=j,locked=int(counts[j-1]),error=float(1000*np.linalg.norm(y.T@y-raw.M)),n=res.nit)
        np.savez(checkpoint,theta=t,w=w,active=active,edges=e,stage=j)
    assert not active.any()
    grid=table.gauge(co.words(t),e)
    q,w,o=re.onebody(raw,grid,w,e,.115,80)
    for j in range(2):
        w,o,st=co.fit(raw,q,w,o,135,10.,3e-7,.01985)
        log('hostfit',shape=shape,j=j,**re.screen(raw,q,e,w,o))
        table.export('host'+shape+'_'+str(j),q,e,w,o,folder='../exports')
if __name__=='__main__':lock(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

