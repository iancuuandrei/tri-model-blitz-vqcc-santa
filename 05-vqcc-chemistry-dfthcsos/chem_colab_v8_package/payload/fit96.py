# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Modified by Astra 96. Extracted math and symbolic functions. See NOTICE.
from weights94 import *
from receipt92 import cpu_info
def store(x,q,w,o,dest):
    np.savez(dest,brot=np.int64(7),angle_words=q,tree_edges=x.e.astype('<i8'),
        U=decode(q[N:],x.e).reshape(*w.shape[:2],N),W=w,H2_I=o+w.sum(1),
        H1_I=x.fixed['H1_I'],Hsym_lower=x.fixed['Hsym_lower'])
def fit(x,q,w,o,num,alpha,eta,cut):
    z=dict(U=decode(q[N:],x.e),W=w,H2_I=o+w.sum(1),tree_edges=x.e,angle_words=q)
    model=Coupled(x,z)
    model.metric(alpha,.0004)
    def fg(t):return model.evaluate(t,alpha,cut,eta,8.e-6)
    sol=minimize(fg,model.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=num,maxls=24,maxcor=14,ftol=1.e-14,gtol=1.e-9))
    w,o,_=model.evaluate(sol.x,output=True)
    wt,ot=rotate(w,o,iters=100)
    return wt,ot,dict(iterations=sol.nit,evals=sol.nfev,stop=str(sol.message),alpha=alpha,eta=eta,cut=cut)
class Copies:
    def __init__(self,x,z):
        self.x=x
        self.q,self.e,self.w=(z[k] for k in ('angle_words','tree_edges','W'))
        self.o=(z['H2_I']-self.w.sum(1)).ravel()
        u=decode(self.q,self.e)
        self.rows=u[:N];self.p=proj(u[:N])
        y=self.y=tensor(u[N:],self.w)
        self.K=(y@y.T)**2
        e=y.T@y-x.M
        self.err=float(np.vdot(e,e))
        self.R=((y@e)*y).sum(1)
        self.L=abs(self.w).sum(1).ravel()
        self.s=self.w.sum(1).ravel()
        self.goal=3.914904
        self.sd=1./np.sqrt(self.K.diagonal()+1e-4)
        self.sz=1./np.sqrt(np.diag(y@y.T)+.003)
    def val(self,t,mu,eps=1e-7,ret=False):
        r=len(self.o); y=self.y
        b=1+t[:r]*self.sd; z=self.o+t[r:]*self.sz
        h=self.x.base-unpack(z@y)
        er,eig,V,vals,perm=matched(h,self.rows)
        E1=np.vdot(er,er)
        rest=self.goal-self.x.g0-np.sum(abs(eig)-eig)
        if rest<1 or b.min()<=.05:return 1e30,np.zeros_like(t)
        rho=.5*sum(z*z/b)/rest
        a=b*rho
        d=a-1
        E2=self.err+2*d@self.R+d@(self.K@d)
        if ret:
            w=self.w*np.sqrt(a.reshape(self.w.shape[0],-1))[:,None,:]
            o=(z/np.sqrt(a)).reshape(self.w.shape[0],-1)
            return w,o,a
        u=z+a*self.s;v=np.hypot(u,eps);l=a*self.L+v
        obj=abs(eig).sum()+.25*sum(l*l/a)
        ga=.5*l*(self.L+u/v*self.s)/a-.25*(l/a)**2
        gz=.5*l*u/v/a
        p1=max(0.,E1-.019965**2);p2=max(0.,E2-.019965**2)
        obj+=mu*(p1*p1+p2*p2)
        ga+=4*mu*p2*(self.R+self.K@d)
        adj=np.empty_like(eig);adj[perm]=self.p@pack(er)
        scale=b@ga
        norm=np.sign(eig)+scale*rho/rest*(np.sign(eig)-1)
        gz+=y@pack(4*mu*p1*er-(V*(norm+4*mu*p1*adj))@V.T)
        gz+=scale*z/(b*rest)
        gb=rho*ga-.5*scale*(z/b)**2/rest
        return obj,np.r_[self.sd*gb,self.sz*gz]
    def optimize(self,path):
        t=np.zeros(2*len(self.o));traj=[]
        # Directional derivative of the complete copy objective, including
        # both error penalties and the implicit scale.
        rng=np.random.default_rng(945)
        test=rng.normal(size=len(t))*1.e-5
        v=rng.normal(size=len(t));v/=np.linalg.norm(v)
        eps=2.e-8;fn=lambda t:self.val(t,2.e6,1.e-5)
        num=(fn(test+eps*v)[0]-fn(test-eps*v)[0])/(2*eps)
        g=fn(test)[1]@v
        assert abs(num-g)<3.e-4*(1+abs(g)),(num,g)
        print('directional derivative',num,g,flush=True)
        for j,(mu,sm,n) in enumerate([(4e6,1e-5,260),(4e7,2e-6,240),(5e8,5e-7,340),(5e9,1e-7,400)]):
            sol=minimize(lambda a:self.val(a,mu,sm),t,method='L-BFGS-B',jac=True,options=dict(ftol=5.e-16,gtol=1.e-10,maxiter=n,maxcor=24,maxls=40))
            t=sol.x
            w,o,a=self.val(t,mu,sm,True)
            f=path/f'scale{j}.npz'
            self.x.e=self.e
            store(self.x,self.q,w,o,f)
            assert np.array_equal(np.load(f)['angle_words'],self.q)
            traj.append(dict(iterations=sol.nit,evals=sol.nfev,name=f.name,min_scale=np.sqrt(a.min()),max_scale=np.sqrt(a.max()),status=str(sol.message)))
            print(j,traj[-1],flush=True)
        savejson(path/'scaling.json',dict(trajectory=traj,gradient=[num,g],process=cpu_info()))
        return [str(path/v['name']) for v in traj]
