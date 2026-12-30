# SPDX-License-Identifier: Apache-2.0
"""Analytic per-copy amplitude tuning at fixed one-body target.
The normalization and the two-body objective are solved on the actual
FeMoCo Gram. All final scores are re-evaluated by the official kernel."""
from lambda88 import *
def trycase(path):
    t,q,w,o=from_archive(path);u=decode(q[N:],t);Y=tensor(u,w)
    anchor=read('lambda_retraction.json')[path.name]
    src=anchor['source'];z0=o.ravel()
    z1=from_archive(anchor['archive'])[3].ravel()*anchor['scale']
    H=h0()
    K=(Y@Y.T)**2
    R=K.sum(1)
    M=target()
    for j in range(0,len(Y),48):
        yy=Y[j:j+48]
        R[j:j+48]-=((yy@M)*yy).sum(1)
    del M
    err=src['error_2']**2
    s=w.sum(1).ravel();L=abs(w).sum(1).ravel()
    def exact(d,z,ev,frac,ridge):
        a=1+d
        if a.min()<.12:return None
        e2=np.sqrt(err+2*d@R+d@(K@d))
        g=g0+np.sum(abs(ev)-ev)+.5*(z*z/a).sum()
        if abs(g-GOAL)>1.e-7 or e2>.019990:return None
        lam=abs(ev).sum()+.25*np.sum((a*L+abs(z+a*s))**2/a)
        return dict(error_2=e2,lambda_eff=np.sqrt(g*(2*lam-g)),scale_min=np.sqrt(a.min()),scale_max=np.sqrt(a.max()),fraction=frac,ridge=ridge)
    opts=[];best=1.e12;targets={}
    for frac in np.linspace(.62,2.1,75):
        z=z0+frac*(z1-z0)
        ev=np.linalg.eigvalsh(H-unpack(z@Y))
        rhs=2*(GOAL-g0-np.sum(abs(ev)-ev))
        targets[float(frac)]=(z,ev,rhs)
    for ridge in [1.e-10,1.e-7,1.e-4,.001,.01,.1]:
        inv=np.linalg.inv(K+ridge*np.eye(len(K)))
        p=-inv@R
        for frac,(z,ev,rhs) in targets.items():
            z2=z*z
            # Direction of minimum quadratic cost for a linearized gap;
            # scalar Newton steps restore the true gap.
            v=inv@z2;a=1+p
            if a.min()<.12:continue
            for _ in range(6):
                a=a+v*((z2/a).sum()-rhs)/((z2/a**2)@v)
                if a.min()<.12:break
            proposal=exact(a-1,z,ev,frac,ridge)
            if proposal is not None:
                opts.append((proposal,a,z))
    assert opts
    opts.sort(key=lambda x:x[0]['lambda_eff'])
    grouped=[];results=[]
    for proposal,a,z in opts:
        if all(abs(prev-proposal['fraction'])>.08 for prev in grouped):
            grouped.append(proposal['fraction'])
        else:continue
        wf=w*np.sqrt(a.reshape(o.shape))[:,None,:];of=(z/np.sqrt(a)).reshape(o.shape)
        h=hprime(u,wf,of);model=One(h,t,7)
        q1,tr=model.shl(23,18,.24)
        q1,seq=model.polish(q1,10)
        proposal.update(e1_screen_mHa=seq[-1])
        results.append(proposal)
        print(path.name,proposal,flush=True)
        if seq[-1]<19.995 or len(grouped)>=5:break
    words=q.copy();words[:N]=q1
    name='scaled_'+path.stem+'.npz'
    np.savez(name,tree_edges=t,angle_words=words,W=wf,U=u.reshape(*w.shape[:2],N),H2_I=of+wf.sum(1),**fixed)
    v=metric(*from_archive(name))
    assert abs(v['error_2']-proposal['error_2'])<1e-8 and abs(v['lambda_eff']-proposal['lambda_eff'])<1e-7
    return dict(trials=results,count=len(opts),metrics=v,drop=src['lambda_eff']-v['lambda_eff'],archive=name,sha=sha(name),peak=peak())
if __name__=='__main__':
    data={}
    for p in (f10(),base(42),base(37)):
        r=trycase(p)
        print('result',p.name,r['drop'],r['metrics'],flush=True)
        data[p.name]=r
        dump('copy_scaling.json',data)
