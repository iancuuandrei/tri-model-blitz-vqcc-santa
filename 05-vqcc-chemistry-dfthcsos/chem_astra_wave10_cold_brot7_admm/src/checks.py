# SPDX-License-Identifier: Apache-2.0
"""Independent gradient and chart checks on rows derived from the cold seed."""
from moves import tree_beam
from integrated import Integrated
from live import Integrated as Live
from continuation import *
def check():
    M,A,G,D=reference()
    U,W=loadvw('base')
    U=U[:2,:16]
    W=W[:2,:16,:8]
    E=hub(U,W)
    y=makeY(U,W)
    M0=y.T@y+.0003*M
    a=gpu(encode_on(U,E))
    x=asvec(a,gpu(W))
    rec={}
    for kind in ['admm','sin','integrated','live']:
        if kind in ('admm','sin'):
            F=PathFit(M0,W.shape,E,kind,1.e-6,1.e-9)
            F.center.copy_((a/unit).round()*unit)
        else:
            F=(Integrated if kind=='integrated' else Live)(M0,W.shape,E,1.e-6)
            if kind=='live':
                F.power=9
                F.step_tau.fill_(.032)
                F.blend.fill_(.73)
        _,_,mass,mu=F.stiffness(x)
        h=.07*t.ones_like(mass)
        F.penalty_set(h,mass*mu.sqrt())
        if hasattr(F,'h'):F.h.copy_(h)
        val,g,_=F.value_grad(x)
        p=x.clone().requires_grad_(True)
        theta,w=F.split(p)
        u,m,_,_=F.forward_angles(theta)
        z,y=F.forward(u,w)
        loss=.25*(y.T@y-F.v).square().sum()+F.regularizer(u,w,z,y)[0]
        if kind=='admm':loss=loss+.5*(F.metric*(theta-F.center).square()).sum()
        else:
            cost=.5*F.metric
            if kind in ('integrated','live'):
                sen2=(w@y.view(F.r,F.c,-1)).square().sum(-1,True)*m.square()
                if kind=='live':
                    param=.004*(sen2/F.step_tau.square())**(F.power/2)
                    cost=F.blend*(2.-2./(1.+param))*sen2+(1-F.blend)*cost
                else:cost=F.h*sen2
            loss=loss+(cost*(64*theta).sin().square()/64**2).sum()
        auto=t.autograd.grad(loss,p)[0]
        delta=float((g-auto).norm()/auto.norm())
        rec[kind]=dict(relative_gradient_error=delta,value_difference=float((val-loss.detach()).abs()))
        print(kind,rec[kind],flush=True)
        assert delta<2.e-4
    V=U.reshape(-1,n)
    q=cpu(tree_beam(gpu(V,t.float64),E)).astype(np.int64)
    chosen=decode_on(q,E)
    refq=np.rint(encode_on(V,E)/unit).astype(np.int64)%128
    err=1-(V*chosen[:,0]).sum(-1)
    err0=1-(V*decode_on(refq,E)).sum(-1)
    assert np.max(err-err0)<1.e-11
    rec['beam']=dict(rows=len(V),max_excess=float(np.max(err-err0)),mean_loss=float(err.mean()))
    print(rec['beam'],flush=True)
    Path('checks.json').write_text(json.dumps(rec,indent=2))
if __name__=='__main__':
    init()
    check()
    clear()
