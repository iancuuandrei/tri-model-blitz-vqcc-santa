# SPDX-License-Identifier: Apache-2.0
"""Astra 94. Fixed-word copy retraction based on #88. Joint coefficient and
amplitude optimization with analytic elimination of the uniform gap scale."""
from recover94 import *
from receipt92 import exact_pass,checkenv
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
def main(path,folder,ccx):
    checkenv()
    p=Path(path).resolve();dest=Path(folder).resolve()
    assert dest.is_relative_to(HERE)
    z=dict(np.load(p))
    if p.parent==HERE.parent/'chem_astra89_certify_v7apex_267m_allgreen/release':
        info=json.loads((HERE/'cold.json').read_text())['reference']
        proof=json.loads((HERE/'control/proof/proof.json').read_text())
    else:
        info=json.loads(p.with_suffix('.cpu.json').read_text())
        proof=json.loads((p.parent/'proof/proof.json').read_text())
    assert info['passes'] and digest(p)==info['sha256']
    import hashlib
    assert proof['word_sha256']==hashlib.sha256(z['angle_words'].tobytes()).hexdigest() and proof['ccx']==ccx
    assert info['official']['lambda_eff']*405*(6439+2*ccx)<267477822.73494348
    dest.mkdir(parents=True,exist_ok=False)
    m=Copies(Raw(),z)
    paths=m.optimize(dest)
    subprocess.run([sys.executable,'-B','-u','receipt92.py',*paths],check=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],int(sys.argv[3]))

