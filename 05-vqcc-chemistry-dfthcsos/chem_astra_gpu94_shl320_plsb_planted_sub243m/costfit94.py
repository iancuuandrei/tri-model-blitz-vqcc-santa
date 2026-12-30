# SPDX-License-Identifier: Apache-2.0
# Astra 94: normalized cost and exact Gram penalties. No angle changes.
from working_set import limit_rss,peak_rss
limit_rss(1040)
# SPDX-License-Identifier: Apache-2.0
# Modified #92, math and symbolic replay excerpts. See NOTICE and adapt92.py.
# Copyright 2026 V2-APEX contributors, changes #82, #85, #92
from physics import *
from scipy.optimize import minimize

step=STEP
sc=SC
support=splitmass
def tensor(u,w):
    return (w.transpose(0,2,1)@proj(u).reshape(*w.shape[:2],-1)).reshape(-1,D)
def exact_refit(u,w,M,sweeps=2):
    """For each rho solve min ||R-P^T W W^T P||_F over rank <= C, PSD, exactly on span(P)."""
    r,b,c=w.shape;w=w.copy();us=u.reshape(r,b,N)
    K=(u@u.T)**2;K=K.reshape(r,b,r,b).transpose(0,2,1,3)
    P=(us[:,:,I]*us[:,:,J]*sc).copy(order='C')
    proj=(P.reshape(-1,len(I))@M).reshape(P.shape)@P.transpose(0,2,1)
    del P
    for _ in range(sweeps):
        for h in range(r):
            a,V=np.linalg.eigh(K[h,h]);live=a>max(a)*1.e-11
            B=V[:,live]/np.sqrt(a[live])
            cross=K[h]@w;cross[h]=0
            X=cross.transpose(1,0,2).reshape(b,-1)
            L=B.T@(proj[h]-X@X.T)@B
            d,Z=np.linalg.eigh(.5*(L+L.T))
            new=B@(Z[:,-c:]*np.sqrt(d[-c:].clip(0)))
            if new.shape[1]<c:new=np.pad(new,((0,0),(0,c-new.shape[1])))
            # Orthogonal alignment to the old copy frame, invariant to physical error.
            l,_,rt=np.linalg.svd(new.T@K[h,h]@w[h])
            w[h]=new@(l@rt)
    return w
class FixedGap:
    """Exact Gram contraction with the residual anchored in FP64."""
    def __init__(self,z,mat):
        self.w0=w=z["W"]
        self.o=z["H2_I"]-w.sum(1)
        self.r,self.b,c=w.shape
        self.u=z["U"].reshape(-1,N)
        p=self.u[:,I]*self.u[:,J]*SC
        y=(w.transpose(0,2,1)@p.reshape(self.r,self.b,-1)).reshape(-1,len(I))
        e=y.T@y-mat
        self.e02=np.vdot(e,e)
        self.k=(p@p.T).reshape(self.r,self.b,self.r,self.b).transpose(0,2,1,3).copy()
        p=p.reshape(self.r,self.b,-1)
        self.lin=(p@e)@p.transpose(0,2,1)
        self.g0=w@w.transpose(0,2,1)
        # Orthogonal right complement of the physical offsets.
class CostFit:
    def __init__(self,raw,z):
        self.raw=raw
        self.f=f=FixedGap(z,raw.M)
        self.w0=f.w0
        self.o=f.o
        self.r,self.b,self.c=self.w0.shape
        self.vs=proj(f.u)
        self.one=decode(z['angle_words'][:76],z['tree_edges'])
        self.p1=proj(self.one)
        self.grid=z['angle_words']
        self.ker=f.k[np.arange(self.r),np.arange(self.r)]
        self.K=self.w0.transpose(0,2,1)@self.ker@self.w0
        self.z=z
        self.x0=np.zeros(self.w0.size+self.o.size)
    def metric(self,alpha,damp):
        ev,L=np.linalg.eigh(self.ker)
        # Approximate smooth curvature of the eigenvalue reconstruction and W^T P.
        sp,R=np.linalg.eigh(self.K+alpha*self.o[:,:,None]*self.o[:,None,:])
        self.L=L
        self.R=R
        self.scale=1./np.sqrt(np.maximum(0,ev[:,:,None])*np.maximum(0,sp[:,None,:])+damp)
        g,V=np.linalg.eigh(self.K)
        self.O=V/np.sqrt(alpha*np.maximum(0,g[:,None,:])+.003)
    def decode(self,x):
        dx=x[:self.w0.size].reshape(self.w0.shape)
        raww=self.w0+self.L@(dx*self.scale)@self.R.transpose(0,2,1)
        o=self.o+(self.O@x[self.w0.size:].reshape(self.r,self.c,1))[:,:,0]
        return raww,o
    def evaluate(self,x,mu=1.e7,cut=.019980,eta=1.e-6,eps=1.e-6,output=False):
        f=self.f
        raww,o=self.decode(x)
        v=(raww@o[:,:,None])[:,:,0]
        base=self.raw.base-unpack(v.ravel()@self.vs)
        e,ev,U,vals,perm=matched(base,self.one)
        err1=np.linalg.norm(e)
        adj=np.empty_like(ev)
        adj[perm]=self.p1@pack(e)
        sign=np.sign(ev)
        rem=3.914904-self.raw.g0-abs(ev).sum()+ev.sum()
        if rem<10:return 1.e20,np.zeros_like(x)
        sq=(o*o).sum(axis=1,keepdims=True)
        a=o/sq
        rho=np.sqrt(.5*sq.sum()/rem)
        wh=raww+(rho-1.)*v[:,:,None]*a[:,None,:]
        oh=o/rho
        delta=wh@wh.transpose(0,2,1)-f.g0
        cov=(f.k@delta[None]@f.k.transpose(0,1,3,2)).sum(1)
        e2sq=f.e02+np.sum((2*f.lin+cov)*delta)
        gw=(f.lin+cov)@wh
        if output:return wh,oh,dict(e1=err1*1000,e2=np.sqrt(e2sq)*1000,rho=rho,
                          lam=np.sqrt(AIM*(2*(np.abs(ev).sum()+dm.lambda_h2(wh,oh))-AIM)))
        d1=max(0.,err1-cut); d2=max(0.,np.sqrt(e2sq)-cut)
        gw*=2*eta*mu*d2/np.sqrt(e2sq)
        weight=eta*mu
        absw=np.hypot(wh,eps)
        b=wh.sum(1)+oh
        ab=np.hypot(b,eps)
        m=absw.sum(1)+ab
        gh=.5*eta*m*b/ab
        gw+=.5*eta*m[:,None,:]*(wh/absw)+gh[:,None,:]
        lam_smooth=np.abs(ev).sum()+.25*np.sum(m*m)
        excess=max(0.,err1-cut)
        price=.5*weight*(d2*d2+excess**2)+eta*(lam_smooth-283.)
        ga=(gw.transpose(0,2,1)@v[:,:,None])[:,:,0]
        drho=np.sum(ga*a)-np.sum(gh*o)/rho**2
        w1=weight*excess/max(err1,1.e-14)
        # d rho / d g_spectral = rho/(2 rem). d g_spectral / d v = -P(sign-1).
        eig=-w1*adj-eta*sign-drho*rho/(2*rem)*(sign-1.)
        dv=(self.vs@pack(w1*e+(U*eig)@U.T)).reshape(v.shape)
        dv+=(rho-1.)*(gw@a[:,:,None])[:,:,0]
        go=gh/rho+drho*rho*o/sq.sum()+(raww.transpose(0,2,1)@dv[:,:,None])[:,:,0]
        go+=(rho-1.)*(ga-2.*a*(o*ga).sum(1,keepdims=True))/sq
        gw+=dv[:,:,None]*o[:,None,:]
        gx=(self.L.transpose(0,2,1)@gw@self.R)*self.scale
        gz=self.O.transpose(0,2,1)@go[:,:,None]
        return float(price*1.e6),np.concatenate((gx.ravel(),gz.ravel()))*1.e6

def main(src,label):
    from receipt92 import cpu_info,checkenv
    from recover94 import store
    checkenv()
    p=Path(src).resolve()
    info=json.loads(p.with_suffix('.raw.json').read_text())
    assert info['passes'] and digest(p)==info['sha256']
    f=HERE/'control'/label;f.mkdir()
    x=Raw();z=dict(np.load(p))
    x.e=z['tree_edges']; q=z['angle_words']
    assert __import__('hashlib').sha256(q.tobytes()).hexdigest()==json.loads((HERE/'control/proof/proof.json').read_text())['word_sha256']
    m=CostFit(x,z);m.metric(.13,.00045)
    t=m.x0.copy()
    rng=np.random.default_rng(945)
    b=rng.normal(size=len(t));b/=np.linalg.norm(b)
    test=t+1.e-4*b
    grad=[]
    fn=lambda a:m.evaluate(a,mu=3.e5,cut=.0197,eps=3.e-6)
    for i in range(3):
        v=rng.normal(size=len(t));v/=np.linalg.norm(v)
        eps=1.e-7
        numeric=(fn(test+eps*v)[0]-fn(test-eps*v)[0])/(2*eps)
        g=fn(test)[1]@v
        print('grad',g,numeric,flush=True)
        assert abs(numeric-g)<.002*(1+abs(g)),(numeric,g)
        grad.append([numeric,g])
    paths=[];stats=[]
    for i,(mu,eps,count) in enumerate([(6.e5,2.e-6,270),(2.4e6,7.e-7,360),(1.2e7,3.e-7,440),(4.e7,1.e-7,380),(1.4e8,5.e-8,400)]):
        sol=minimize(lambda v:m.evaluate(v,mu=mu,cut=.019978,eps=eps),t,method='L-BFGS-B',jac=True,options=dict(ftol=5.e-15,gtol=1.e-10,maxiter=count,maxcor=24,maxls=36))
        t=sol.x
        w,o,_=m.evaluate(t,output=True)
        path=f/f't{i}.npz'
        store(x,q,w,o,path)
        assert np.array_equal(q,np.load(path)['angle_words'])
        paths.append(str(path))
        row=dict(k=i,iterations=sol.nit,evals=sol.nfev,mu=mu,eps=eps,reason=str(sol.message))
        stats.append(row);print(row,peak_rss(),flush=True)
    savejson(f/'path.json',dict(input=info['sha256'],gradient=grad,steps=stats,process=cpu_info()))
    subprocess.run([sys.executable,'-B','-u','receipt92.py',*paths],check=True)
if __name__=='__main__':main(*sys.argv[1:])
