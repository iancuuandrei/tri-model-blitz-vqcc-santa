# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Modified by Astra 96. Extracted math and symbolic functions. See NOTICE.
from physics import *
from grouped import y_of
def adjust(raw,tree,q,w,o,cap=46.935,cut=.01945,mu=.002,regular=.5):
    rows=decode(q[:76],tree)
    u=decode(q[76:],tree)
    r,b,c=w.shape
    norms=np.linalg.norm(o,axis=1)
    z=proj(u).reshape(r,b,-1)
    v=(w@o[:,:,None]).reshape(-1)
    base=raw.base-unpack(v@z.reshape(r*b,-1))
    # Baseline normalization excess is measured before the W update.
    tax=dm.lambda_h2(w,o)-.25*np.vdot(o,o)
    maxpos=cap**2/AIM+raw.g0-2*tax
    Q=z@z.transpose(0,2,1)
    d,R=np.linalg.eigh(Q)
    L=R/np.sqrt(np.maximum(0,d)[:,None,:]+mu)
    ly=(L.transpose(0,2,1)@z).reshape(r*b,-1)
    del z
    p=proj(rows)
    def fg(x):
        h=base-unpack(x@ly)
        e,ev,U,vals,perm=matched(h,rows)
        e1=np.linalg.norm(e)
        adj=np.empty_like(ev)
        adj[perm]=p@pack(e)
        s=np.sign(ev)
        a=max(e1-cut,0.)
        b=max(2*ev.clip(min=0).sum()-maxpos,0.)
        c=raw.g0+abs(ev).sum()-ev.sum()+.5*np.vdot(o,o)-AIM
        f=.5*(250.*a*a+2.*b*b+6.*c*c+regular*(x@x))
        pull=-250.*a*adj/max(e1,1.e-12)-2.*b*(1.+s)-6.*c*(s-1.)
        grad=ly@pack(250.*a*e/max(e1,1.e-12)+(U*pull)@U.T)+regular*x
        return f*1.e6,grad*1.e6
    x=np.zeros(len(v))
    f0,g=fg(x)
    direction=g/max(1.e-18,np.linalg.norm(g))
    eps=1.e-8
    numeric=(fg(x+eps*direction)[0]-fg(x-eps*direction)[0])/(2*eps)
    opt=minimize(fg,x,jac=True,method='L-BFGS-B',
         options=dict(maxiter=120,ftol=1.e-13,gtol=1.e-8,maxcor=14,maxls=15))
    dv=L@opt.x.reshape(r,b,1)
    wf=w+dv*(o/(norms[:,None]**2))[:,None,:]
    yf=y_of(u,wf)
    ww,oo=gap_retract(raw,yf,wf,o)
    assert np.max(abs(ww@oo[:,:,None]-wf@o[:,:,None]))<1.e-10
    return ww,oo,dict(n=opt.nit,evals=opt.nfev,merit=opt.fun,before=f0,dir_grad=g@direction,
                     numeric=numeric,delta_w=np.linalg.norm(ww-w),delta_v=np.linalg.norm(dv))
def target(raw,y,w,o,rows,cap,cut=.0196,mu=0.005):
    """Use H=B-Z.Y as the local coordinate and the eigensystem's exact derivative.
    Positive spectral mass controls the attainable lambda at fixed gap.
    The offset-dependent weight retraction is done only after this solve.
    """
    z=o.ravel()
    er,ev,v,vals,perm=matched(raw.base-unpack(z@y),rows)
    tax=dm.lambda_h2(w,o)-.25*(z@z)
    maxpos=cap**2/AIM+raw.g0-2*tax
    Q=y@y.T
    d,R=np.linalg.eigh(Q)
    L=R/np.sqrt(np.maximum(0,d)+mu)
    ly=L.T@y
    base=raw.base-unpack(z@y)
    p=proj(rows)
    def fg(x):
        u=z+L@x
        h=base-unpack(x@ly)
        e,ev,v,vals,perm=matched(h,rows)
        e1=np.linalg.norm(e)
        adj=np.empty_like(ev)
        adj[perm]=p@pack(e)
        grad=ly@pack(e-(v*adj)@v.T)/max(e1,1.e-12)
        sign=np.clip(ev*1.e5,-1.,1.)
        pos=2*ev.clip(min=0).sum()
        slope=-ly@pack((v*(1.+sign))@v.T)
        gap=raw.g0+abs(ev).sum()-ev.sum()+.5*(u@u)
        gdiff=L.T@u-ly@pack((v*(sign-1.))@v.T)
        a=max(e1-cut,0.)
        b=max(pos-maxpos,0.)
        c=gap-AIM
        # The true chemistry and the full L1 normalization are recomputed
        # on the integer table independently, outside this surrogate.
        f=.5*(1.e6*a*a+1.e3*b*b+60.*c*c+x@x)
        return f,1.e6*a*grad+1.e3*b*slope+60.*c*gdiff+x
    opt=minimize(fg,np.zeros(len(z)),jac=True,method='L-BFGS-B',
         options=dict(maxiter=340,ftol=1.e-13,gtol=1.e-9,maxcor=14,maxls=40))
    zz=(z+L@opt.x).reshape(o.shape)
    wf,of=gap_retract(raw,y,w,zz)
    return wf,of,dict(n=opt.nit,evals=opt.nfev,merit=opt.fun,delta_o=np.linalg.norm(zz-o),delta_w=np.linalg.norm(wf-w))
