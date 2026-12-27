# SPDX-License-Identifier: Apache-2.0
"""All-angle periodic path with the derivative of the incoming amplitude and row sensitivity."""
from continuation import *
from adaptive import adjust
from weights import refit
class Integrated(PathFit):
    def __init__(self,M,shape,E,price):
        super().__init__(M,shape,E,'sin',price,2e-10)
        desc=np.eye(n)
        mask=np.zeros((n-1,n))
        for k in range(n-2,-1,-1):
            p,r=E[k]
            desc[p]+=desc[r];mask[k]=desc[p]
        self.sub=gpu(mask)
        self.h=t.zeros_like(self.mask)
        self.step_tau=gpu(1.e4)
        self.force=gpu(0.)
        self.blend=gpu(1.)
        self.reg=self.regularizer
    def value_grad(self,x):
        a,w=self.split(x)
        u,mass,co,si=self.forward_angles(a)
        z,y=self.forward(u,w)
        res=t.addmm(self.v,y.T,y,beta=-1.)
        err2=res.square().sum()
        g=(y@res).view(self.r,self.c,-1)
        Y=y.view_as(g)
        P=w@Y
        mu=P.square().sum(-1,True)
        ratio=mu*mass.square()/self.step_tau.square()
        v=.004*ratio**(self.power*.5)
        h=2.-2./(1.+v)
        sensitivity=1.+self.power*.5/(1.+v)
        h=t.where(self.force>0,self.force,h)
        sensitivity=t.where(self.force>0,1.,sensitivity)
        raw=h*(64*a).sin().square()/64**2
        charge=self.blend*mu*mass.square()*h+(1.-self.blend)*.5*self.metric
        loss=(charge*(64*a).sin().square()/64**2).sum()
        factor=self.blend*raw*sensitivity
        risk=(factor*mass.square()).sum(-1,True)
        dP=(2*risk)*P
        dY=g+w.mT@dP
        dw=z@dY.mT+dP@Y.mT
        gz=w@dY
        gu=t.index_select(gz/self.fac,-1,self.ix).reshape(-1,n,n)
        du=2*(gu@u.reshape(-1,n,1)).reshape_as(u)+2*u*(mu*factor@self.sub)
        val,gu,gw=self.regularizer(u,w,z,y)
        dtheta=self.backward_angles(du+gu,mass,co,si)+charge*(128*a).sin()/64
        return .25*err2+val+loss,asvec(dtheta,dw+gw),err2
def optimize(src,dst,top,count,inner,power,price):
    M,A,G,D=reference();Dn=D/np.linalg.norm(D)
    U,W=loadvw(src)
    E=np.load(top+'.npy') if top.startswith('tree') else hub(U,W,top)
    print(dst,tree_info(E),flush=True)
    F=Integrated(M+.0021*np.outer(Dn,Dn),W.shape,E,price)
    x=asvec(gpu(encode_on(U,E)),gpu(W))
    F.power=power
    fn=solver(F,x,hist=15,eps=.000105)
    x=fn(x,550)
    start=time.monotonic();rec=[]
    # Price the full derivative of the temperature-dependent stiffness.
    # The final three stages apply uniform relative curvature.
    ramp=np.r_[np.geomspace(.94,.048,int(count*.53),endpoint=False),np.geomspace(.048,.0007,count-int(count*.53)),.00025,.0001,.00004]
    for k,tau in enumerate(ramp):
        a,w=F.split(x)
        z,g,mass,mu=F.stiffness(x)
        sen=mass*mu.sqrt()
        ratio=(sen/tau).clamp(max=15)
        h=(.008*ratio**power).clamp(min=1e-8,max=2.)
        if k>=count:h.fill_([2.,12.,72.][k-count])
        F.blend.fill_(min(1.,max(0.,(.77-k/count)/.22)))
        F.step_tau.fill_(tau)
        if k>=count:F.force.fill_([2.,12.,72.][k-count])
        F.penalty_set(h,sen)
        x=fn(x,inner)
        if k%10==0 or k==count+2:
            block=adjust(x,F,M,A,G,D,E)
            a,w=F.split(x)
            val=float(F.value_grad(x)[2].sqrt()*1000)
            snapped=float(F.value_grad(asvec((a/unit).round()*unit,w))[2].sqrt()*1000)
            rec.append(dict(k=k,objective=val,snap=snapped,joint=block,seconds=round(time.monotonic()-start,1)))
            print(dst,rec[-1],flush=True)
    a,w=F.split(x)
    q=np.rint(cpu(a).astype(float)/unit).astype(np.int64)%128
    W=cpu(w).astype(float)
    grid_save(dst+'raw',q,W,E,M,steps=rec)
    W=refit(q,W,E,M+.0021*np.outer(Dn,Dn),2200,price)
    grid_save(dst,q,W,E,M,steps=rec)
if __name__=='__main__':
    init()
    for arg in sys.argv[1:]:
        data=arg.split(':')
        optimize(*data[:3],*map(int,data[3:5]),*map(float,data[5:]))
        clear()


