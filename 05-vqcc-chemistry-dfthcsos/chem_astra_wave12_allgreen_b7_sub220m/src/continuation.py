# SPDX-License-Identifier: Apache-2.0
"""All-angle consensus and periodic homotopy. No angle mask or ordered locking."""
from common import *
class PathFit(Transport):
    def __init__(self,M,shape,E,kind,price,loc):
        super().__init__(M,shape,E,0.)
        self.frac=gpu(0.)
        self.scale=t.ones_like(self.mask)
        self.center=t.zeros_like(self.mask)
        self.price=gpu(price)
        self.loc=gpu(loc)
        self.kind=kind
        self.reg=self.regularizer
    def regularizer(self,u,w,z,y):
        wa=(w.square()+1.e-12).sqrt()
        s=w.sum(1,True)
        a=wa.sum(1,True)
        sa=(s.square()+1e-12).sqrt()
        term=a+.465*sa
        k=self.price
        val=k/16*(term.square()-1.465**2*sa.square()).sum()+.5e-7*w.square().sum()
        wgrad=k/8*(term*w/wa+(.465*term-1.465**2*sa)*s/sa)+1e-7*w
        # IPR, with smoothing to penalize the dense tails too.
        p=(u**4).sum(-1,True).reciprocal()
        ua=(u.square()+1.e-6).sqrt()
        val+=self.loc*(p.sum()+.5*ua.sum())
        return val,self.loc*(-4*u**3*p.square()+.5*u/ua),wgrad
    def inverse(self,w,gram,eps):
        wa=(w.square()+1.e-12).sqrt()
        term=wa.sum(1,True)+.465*abs(w.sum(1,True))
        damp=(self.price/8)*term/wa+eps
        return t.cholesky_inverse(t.linalg.cholesky(gram[:,None]+t.diag_embed(damp)))
    def value_grad(self,x):
        # Base Chart has zero built-in pull. Every coordinate is live.
        val,g,err=super().value_grad(x)
        a,_=self.split(x)
        ga,_=self.split(g)
        if self.kind=='sin':
            val+=((self.metric/(2*64**2))*(64*a).sin().square()).sum()
            ga.add_(self.metric/128*(128*a).sin())
        else:
            d=a-self.center
            val+=.5*(self.metric*d.square()).sum()
            ga.add_(self.metric*d)
        return val,g,err
    def penalty_set(self,h,sen):
        self.metric.copy_(h*2*sen.square())
        self.scale.copy_((1+2*h).rsqrt())
        self.frac.copy_((h/(h+.08)).mean())
def run(src,tag,kind,mode,num,inner,power,price,loc,dual_step,prox_steps=3):
    start=time.monotonic()
    M,A,G,D=reference()
    U,W=loadvw(src)
    Dn=D/np.linalg.norm(D)
    target=M+.00212*np.outer(Dn,Dn)
    E=hub(U,W,mode)
    F=PathFit(target,W.shape,E,kind,price,loc)
    x=asvec(gpu(encode_on(U,E)),gpu(W))
    _a,w=F.split(x)
    assert float((gpu(U)-F.forward_angles(_a)[0]).abs().max())<2e-6
    fn=solver(F,x,hist=13,eps=.00020)
    x=fn(x,670)
    a,w=F.split(x)
    U=cpu(F.forward_angles(a)[0]).astype(float);W=cpu(w).astype(float)
    print(tag,'localized',calc(U,W,M)[0]*1000,'IPR',(1/(U**4).sum(2)).mean(),flush=True)
    F.loc.fill_(loc*.1)
    z=(a/unit).round()*unit
    dual=t.zeros_like(z)
    prev=t.zeros_like(z)
    log=[]
    # h is the ratio of penalty curvature to the local unrefitted GN
    # curvature. Uniform relative pricing and a sensitivity-dependent
    # temperature are both implemented. Rescale dual as rho changes.
    for k in range(num+4):
        a,w=F.split(x)
        _,_,mass,mu=F.stiffness(x)
        sen=mass*mu.sqrt()
        frac=min(1.,k/(num-1))
        if power>0:
            cutoff=.68*(.00036/.68)**frac
            h=.042*(sen/cutoff)**power
        else:h=t.full_like(sen,.00001*3e6**frac)
        h=h.clamp(min=1e-7,max=12.)
        if k>=num:h.fill_([1.,4.,14.,70.][k-num]);h=t.maximum(h,prev)
        if k==num+3:h.fill_(100.)
        F.penalty_set(h,sen)
        if kind!='sin':
            dual.mul_(prev/h)
            F.center.copy_(z-dual)
        x=fn(x,inner if k<num else max(inner,155))
        a,w=F.split(x)
        old=z
        z=((a+dual)/unit).round()*unit
        if kind=='admm':dual.add_(a-z,alpha=dual_step)
        elif kind=='warm':dual.add_((a-z)*h/(h+.1),alpha=dual_step)
        elif kind not in ('sin','prox'):raise ValueError(kind)
        prev=h
        if k%4==0 or k>=num-1:
            d=(a/unit-(a/unit).round()).abs()
            raw=F.value_grad(x)[2].sqrt()*1000
            snapped=F.value_grad(asvec((a/unit).round()*unit,w))[2].sqrt()*1000
            rec=dict(k=k,objective_e2=float(raw),snap_e2=float(snapped),max_step=float(d.max()),
                     weighted_rms=float((sen*d).norm()/sen.norm()),moved=int((old!=z).sum()),seconds=round(time.monotonic()-start,2))
            log.append(rec)
            print(tag,rec,flush=True)
        if k==num-1:F.loc.zero_()
    # Very low-amplitude coordinates may have zero or near-zero curvature.
    # Run an explicit final proximity solve before committing the integer table.
    for k in range(int(prox_steps)):
        a,w=F.split(x)
        d=a/unit-(a/unit).round()
        if float(d.abs().max())<.05:break
        z=(a/unit).round()*unit
        F.center.copy_(z)
        F.metric.clamp_(min=3e-4)
        # Diagonal proximal step, including the complete smooth loss gradient.
        _,g,_=F.value_grad(x)
        ga,_=F.split(g)
        a.sub_(ga/F.metric)
        if prox_steps>3 and k>=15:F.metric.mul_(2)
        print('proximal',k,'max delta',float((a/unit-(a/unit).round()).abs().max()),flush=True)
    a,w=F.split(x)
    q=np.rint(cpu(a).astype(float)/unit).astype(np.int64)%128
    W=cpu(w).astype(float)
    grid_save(tag+'raw',q,W,E,M,steps=log,kind=kind)
    # Refit signed weights after snap without any further angular changes.
    F.mask.zero_()
    F.metric.zero_()
    F.scale.zero_()
    F.loc.zero_()
    a.copy_((a/unit).round()*unit)
    x=fn(x,950)
    W=cpu(F.split(x)[1]).astype(float)
    grid_save(tag,q,W,E,M,steps=log,kind=kind)
    print('runtime',time.monotonic()-start,flush=True)
if __name__=='__main__':
    init()
    for arg in sys.argv[1:]:
        data=arg.split(':')
        run(*data[:4],*map(int,data[4:6]),*map(float,data[6:]))
        clear()

