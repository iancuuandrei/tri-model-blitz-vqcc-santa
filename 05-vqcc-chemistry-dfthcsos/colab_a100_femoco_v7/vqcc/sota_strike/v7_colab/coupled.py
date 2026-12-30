# SPDX-License-Identifier: Apache-2.0
"""Joint two-sector optimization on a fixed post-sign grid, with an exact gap retraction.
The coefficient adjoints include the sensitivity of the gap scaling and the actual
eigenvalue assignment. The nonsmooth Lambda is smoothed only in the search.
"""
from restore import *
from physics import pack,proj,AIM,dm,FixedGap,layout
from scipy.optimize import minimize
from parallel_fit import rederive

class Coupled:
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
    def evaluate(self,x,weight=4.,cut=.01950,eta=1.e-6,eps=1.e-5,output=False):
        f=self.f
        raww,o=self.decode(x)
        v=(raww@o[:,:,None])[:,:,0]
        base=self.raw.base-unpack(v.ravel()@self.vs)
        e,ev,U,vals,perm=matched(base,self.one)
        err1=np.linalg.norm(e)
        adj=np.empty_like(ev)
        adj[perm]=self.p1@pack(e)
        sign=np.sign(ev)
        rem=AIM-self.raw.g0-abs(ev).sum()+ev.sum()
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
        absw=np.hypot(wh,eps)
        b=wh.sum(1)+oh
        ab=np.hypot(b,eps)
        m=absw.sum(1)+ab
        gh=.5*eta*m*b/ab
        gw+=.5*eta*m[:,None,:]*(wh/absw)+gh[:,None,:]
        lam_smooth=np.abs(ev).sum()+.25*np.sum(m*m)
        excess=max(0.,err1-cut)
        price=.25*e2sq+.5*weight*excess**2+eta*(lam_smooth-283.)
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

    def optimize(self,eng,tag,schedule=None):
        if schedule is None:
            schedule=[(1.6,.01955,2.e-6,1.e-5,260),(6.,.01962,7.e-7,4.e-6,310),(14.,.01967,2.4e-7,2.e-6,335)]
        recs=[]
        z=self.z
        model=self
        for j,(weight,cut,eta,eps,n) in enumerate(schedule):
            if j:
                model=Coupled(self.raw,z)
            model.metric(weight,.0004)
            x=model.x0
            obj=lambda x:model.evaluate(x,weight,cut,eta,eps)
            if j==0:
                rng=np.random.default_rng(921)
                trial=rng.normal(size=len(x))
                trial/=np.linalg.norm(trial)
                x=trial*1.e-5
                d=rng.normal(size=len(x))
                d/=np.linalg.norm(d)
                numeric=(obj(x+1.e-8*d)[0]-obj(x-1.e-8*d)[0])/2.e-8
                analytic=obj(x)[1]@d
                eng.log('coupled_gradient',numeric=numeric,analytic=analytic)
                assert abs(numeric-analytic)<max(2.e-3,.001*abs(analytic))
                x=model.x0
            opt=minimize(obj,x,jac=True,method='L-BFGS-B',options=dict(maxiter=n,maxls=20,maxcor=14,gtol=1.e-9,ftol=1.e-14))
            w,o,v=model.evaluate(opt.x,output=True)
            w,o=rotate(w,o,iters=180)
            eng.log('coupled',phase=j,steps=opt.nit,evaluations=opt.nfev,before=model.evaluate(x,output=True)[2],after=v)
            rec=eng.checks.trial(eng,tag+str(j),self.grid[76:],w,self.grid[:76],o)
            a=rec['official']
            assert abs(a['E_gap']-AIM)<1.e-8 and abs(a['error_2']*1000-v['e2'])<1.e-6
            assert abs(a['error_1']*1000-v['e1'])<1.e-6
            recs.append(rec)
            z=read_candidate(eng,rec)
            if rec['gate'] and j>=1:break
        return recs

def run(raw,name,source,candidate,label):
    root=HERE/'runs'/name
    prev=root/source
    info=json.loads((prev/'report.json').read_text())
    path=prev/'candidates'/candidate/'candidate.npz'
    assert digest(path)==json.loads((path.parent/'dfthc_math.json').read_text())['archive_sha256']
    meta=rederive(path,json.loads((root/info['source']/'plans.json').read_text()))
    state=dict(np.load(path,allow_pickle=False))
    tie=layout(*state['W'].shape[:2])
    log=LogCPU(root/label)
    log('start',source=source,candidate=candidate,input_hash=digest(path))
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=state['tree_edges'],log=log,checks=reader,keep_words=True)
        recs=Coupled(raw,state).optimize(eng,'joint')
        best=min(recs,key=priority)
        fn=release(eng,name,meta,best) if admissible(best) else None
        savejson(log.path/'plans.json',meta)
        savejson(log.path/'report.json',dict(best=best,source=info['source'],archive=fn,followers=len(meta['plans'])))
        log('done',published=fn,metrics=best['official'])
if __name__=='__main__':
    raw=Raw();raw.dual()
    run(raw,*sys.argv[1:])
