# SPDX-License-Identifier: Apache-2.0
"""Conditional variance pricing, all-coordinate alternating offset / chart fit."""
from continuation import *
from weights import refit
from evaluate import assignment
def adjust(x,F,M,A,G,D,E):
    # Minimize the offset objective for this Y. While the one-body rows are
    # continuous they have an exact zero-cost minimizer in the eigenchart.
    a,w=F.split(x)
    U=cpu(F.forward_angles(a)[0]).astype(float);W=cpu(w).astype(float)
    Y=makeY(U,W)
    o=signed_offsets(A,Y,D,W,.12,100)
    R,O,H=correct(W,o,A,Y,G,3.914902)
    theta1=encode_on(np.linalg.eigh(H)[1].T,E)
    u1=math.reconstruct_u_vectors(theta1/np.pi,E)
    Yn=makeY(U,R)
    row=metrics(H,G,R,O,u1,np.linalg.norm(Yn.T@Yn-M))
    assert row['error_1']<2e-6 and abs(row['E_gap']-3.914902)<1e-8
    w.copy_(gpu(R))
    return dict(e1=row['error_1'],e2=row['error_2'],gap=row['E_gap'],Lambda=row['Lambda'],leff=row['lambda_eff'])
def experiments(src,top,tag,kind,count,inner,mix,price,conf,steep):
    M,A,G,D=reference();Dn=D/np.linalg.norm(D)
    U,W=loadvw(src)
    E=np.load(top+'.npy') if top.startswith('tree') else hub(U,W,top)
    print(tag,tree_info(E),'mix',mix,'price',price,'conf',conf,'kind',kind,flush=True)
    F=PathFit(M+.0021*np.outer(Dn,Dn),W.shape,E,kind,price,4.e-10)
    x=asvec(gpu(encode_on(U,E)),gpu(W))
    fn=solver(F,x,hist=15,eps=.000115)
    x=fn(x,690)
    initial=adjust(x,F,M,A,G,D,E)
    print(tag,'continuous',initial,flush=True)
    a,w=F.split(x)
    z=(a/unit).round()*unit
    dual=t.zeros_like(z)
    prev=t.zeros_like(z)
    start=time.monotonic();rec=[]
    # Interpolate between full and conditional sensitivity, using a
    # regularized orbital Gram matrix to price nearby compensators.
    for k in range(count+3):
        a,w=F.split(x)
        u,mass,co,si=F.forward_angles(a)
        _,y=F.forward(u,w)
        P=(w@y.view(F.r,F.c,-1)).flatten(0,1)
        V=u.flatten(0,1)
        K=(P@P.T)*(V@V.T)
        diag=K.diagonal()
        mu=diag.clone().view(F.r,F.b,1).clamp_min(1.e-14)
        diag.add_(.0015*(diag+.005*diag.mean()))
        cond=t.cholesky_inverse(t.linalg.cholesky(K)).diagonal().reciprocal().view_as(mu)
        sens=(mu**(1.-mix)*cond**mix).sqrt()*mass.abs()
        v=a/unit
        distance=(v-v.round()).abs()
        charge=sens*(1.025-2*distance)**conf
        # The threshold follows the evolving spectrum (including changes
        # in row norms), without a fixed count of committed angles.
        p=min(1.,k/(count-1))
        cutoff=.58*(.00032/.58)**(p**1.18)
        h=(.022*(charge/cutoff).clamp(max=20.)**steep).clamp(1e-8,4.)
        h=t.maximum(h,.7*prev)
        if k>=count:h.fill_([2.,10.,70.][k-count]);h=t.maximum(h,prev)
        F.penalty_set(h,mass.abs()*mu.sqrt())
        if kind!='sin':
            dual.mul_(prev/h)
            F.center.copy_(z-dual)
        x=fn(x,inner if k<count else max(inner,155))
        a,w=F.split(x)
        old=z
        z=((a+dual)/unit).round()*unit
        if kind=='warm':dual.add_((a-z)*h/(h+.15),alpha=.85)
        prev=h
        if k%10==0 or k==count+2:
            block=adjust(x,F,M,A,G,D,E)
            a,w=F.split(x)
            val=float(F.value_grad(x)[2].sqrt()*1000)
            snapped=float(F.value_grad(asvec((a/unit).round()*unit,w))[2].sqrt()*1000)
            rec.append(dict(k=k,objective=val,snap=snapped,moved=int((old!=z).sum()),joint=block,seconds=round(time.monotonic()-start,1)))
            print(tag,rec[-1],flush=True)
    a,w=F.split(x)
    F.metric.clamp_(min=3.e-4)
    for k in range(40):
        d=a/unit-(a/unit).round()
        if float(d.abs().max())<.05:break
        F.center.copy_((a/unit).round()*unit)
        _,g,_=F.value_grad(x)
        ga,_=F.split(g)
        a.sub_(ga/F.metric)
        if k>=15:F.metric.mul_(2)
    dmax=float((a/unit-(a/unit).round()).abs().max())
    print(tag,'pre-snap max',dmax,flush=True)
    q=np.rint(cpu(a).astype(float)/unit).astype(np.int64)%128
    W=cpu(w).astype(float)
    grid_save(tag+'raw',q,W,E,M,steps=rec,pre_snap_max=dmax)
    W=refit(q,W,E,M+.0021*np.outer(Dn,Dn),1750,price)
    grid_save(tag,q,W,E,M,steps=rec,pre_snap_max=dmax)
if __name__=='__main__':
    init()
    for arg in sys.argv[1:]:
        data=arg.split(':')
        experiments(*data[:4],*map(int,data[4:6]),*map(float,data[6:]))
        clear()
