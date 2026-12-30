# SPDX-License-Identifier: Apache-2.0
"""Independent CPU control. Joint W, offsets and free one-body prefix at fixed two-body rows."""
from joint1 import *
from scipy.optimize import minimize
class Mixed(co.Coupled):
    def solve(self,stop,e,weight,cut,steps):
        self.metric(weight,.00015)
        x=self.grid[:N].copy()
        H=self.raw.base-full(self.o.ravel()@tensor(self.z['U'],self.w0))
        _,_,_,val,_=co.matched(H,self.one)
        _,amp=co.chart_gradient(x,e,np.zeros((N,N)))
        diag=1/np.maximum(np.abs(amp[:,:stop]*val[:,None])*np.sqrt(2*weight),.0004)
        def fg(z,output=False):
            y=x.copy()
            y[:,:stop]+=z[len(self.x0):].reshape(N,stop)*diag/co.STEP
            self.one=co.decode(y,e)
            self.p1=co.proj(self.one)
            args=z[:len(self.x0)]
            if output:
                w,o,m=self.evaluate(args,output=True)
                return w,o,rephase(y,e,stop)[0],m
            cost,g=self.evaluate(args,weight,cut,0.)
            raww,off=self.decode(args)
            H=self.raw.base-full((raww@off[:,:,None]).ravel()@self.vs)
            E,_,_,vals,_=co.matched(H,self.one)
            err=np.linalg.norm(E)
            g1,_=co.chart_gradient(y,e,2*vals[:,None]*(self.one@E))
            return cost,np.r_[g,(g1[:,:stop]*diag).ravel()*(1.e6*weight*max(0.,1-cut/max(1.e-16,err)))]
        z0=np.r_[self.x0,np.zeros(N*stop)]
        res=minimize(fg,z0,jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1.e-14,maxls=22,maxcor=14,gtol=1.e-8))
        return fg(res.x,True),int(res.nit)
def run(key):
    raw=Chemistry()
    raw.M=np.load(ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'M.npy',mmap_mode='r')
    with np.load(f'waves/{key}.npz') as z:
        x,e,w,o,L,spec=z['x'],z['edges'],z['W'],z['H2_I'],z['locked'],z['spec']
    stop=5*int(min(L)); hist=[]
    u=co.decode(x[N:],e).reshape(*w.shape[:2],N)
    for idx,(alpha,cut,steps) in enumerate([(0.12,.0168,240),(.4,.0166,180),(.06,.0165,140)]):
        model=Mixed(raw,dict(U=u,W=w,H2_I=o+w.sum(1),tree_edges=e,angle_words=x))
        (w,o,v,info),nit=model.solve(stop,e,alpha,cut,steps)
        del model
        x[:N]=v
        y=tensor(u,w)
        m,H=co.summary(raw,y,w,o,co.decode(v,e))
        err2=1000*np.linalg.norm(y.T@y-raw.M)
        assert abs(info['e2']-err2)<1.e-7 and abs(info['e1']-m['e1_mHa'])<1.e-7
        row=dict(**m,e2_mHa=err2,alpha=alpha,cut=cut,nit=nit,rss=peak(),key=key)
        hist.append(row)
        np.savez(f'runs/{key}_joint{idx}.npz',x=x,edges=e,W=w,H2_I=o,locked=L,spec=spec)
        print(row,flush=True)
        save(f'receipts/{key}_joint.json',hist)
        if nit<3:break
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)

