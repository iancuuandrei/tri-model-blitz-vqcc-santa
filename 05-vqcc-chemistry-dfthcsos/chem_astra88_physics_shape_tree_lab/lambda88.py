# SPDX-License-Identifier: Apache-2.0
"""Change the physical Gram slightly, using exact gap retractions.
Let the desired coefficient be H0 - Y^T z, then scale W by rho and z by
1/rho. This preserves that coefficient for every retraction, while changing
the two-body metric by a quadratic polynomial in rho^2 - 1."""
from dual88 import *
GOAL=3.914912
def optimize(path):
    t,q,w,o=from_archive(path)
    u=decode(q[N:],t);Y=tensor(u,w);M=target()
    local=read('baseline.json')[path.name]['metrics']
    y2=Y@Y.T
    norm2=np.vdot(y2,y2)
    Mnorm=np.sum(np.load('spectrum.npy')**2)
    err=local['error_2']**2;cross=.5*(norm2+err-Mnorm)
    del M
    L=abs(w).sum(1).ravel();s=w.sum(1).ravel()
    H=h0()
    def state(z):
        d,V=np.linalg.eigh(H-unpack(z@Y))
        pos=np.sum(d.clip(0))
        left=GOAL-g0+np.sum(d-abs(d))
        if left<=0:return None
        a=.5*z@z/left
        if a<.9 or a>1.1:return None
        f=F+2*pos+.5*np.sum((a*L+abs(z+a*s))**2-z**2)/a
        e2=np.sqrt(err+2*(a-1)*cross+(a-1)**2*norm2)
        return np.sqrt(GOAL*f),e2,np.sqrt(a),pos
    # Candidate offsets from feasible spectral dual multipliers. Scale
    # search in coefficient space is independent of loader synthesis.
    ev,V=np.linalg.eigh(H-unpack(o.ravel()@Y));z=(-2*V*(ev<0))@V.T;z=z[ii,jj]*fac
    start=o.ravel()
    directions=[('radial',-.01*start)]
    for i,mu in enumerate((16.,6.,2.,.7,.2)):
        z,_,_=cert(Y,w,mu,True,z,180 if i==0 else 85)
        y=Y@z;v=y+(1-1/mu)*s
        new=np.sign(v)*np.maximum(abs(v)-L/mu,0)-s
        directions.append((str(mu),new-start))
    best=local['lambda_eff'];point=start;tr=[]
    for label,dr in directions:
        lo=0.;hi=1.
        for _ in range(26):
            trial=state(start+dr*hi)
            if trial is None or trial[1]>.019996:break
            hi*=1.5
        for _ in range(28):
            mid=.5*(lo+hi);trial=state(start+dr*mid)
            if trial is None or trial[1]>.019996:hi=mid
            else:lo=mid
        winner=1.e10
        for frac in np.linspace(.0,1.,33):
            z0=start+dr*(frac*lo);trial=state(z0)
            if trial is None or trial[1]>.019997:continue
            val,e2,rho,pos=trial;winner=min(winner,val)
            if val<best:best=val;point=z0
        tr.append([label,lo,winner])
    lam,e2,rho,pos=state(point)
    wf=w*rho;of=point.reshape(o.shape)/rho
    hf=hprime(u,wf,of)
    model=One(hf,t,7)
    a,_=model.shl(23,18,.24);a,seq=model.polish(a,10)
    qq=q.copy();qq[:N]=a
    out='lambda_'+path.stem+'.npz'
    np.savez(out,tree_edges=t,angle_words=qq,U=u.reshape(*w.shape[:2],N),W=wf,H2_I=of+wf.sum(1),**fixed)
    t,qq,wf,of=from_archive(out)
    met=metric(t,qq,wf,of)
    assert abs(met['error_2']-e2)<1e-8 and abs(met['lambda_eff']-lam)<1e-7
    gain=local['lambda_eff']-met['lambda_eff']
    print(path.name,gain,met,flush=True)
    return dict(trials=tr,scale=rho,positive=pos,trace=seq,source=local,actual=met,delta=gain,archive=out,sha=sha(out),peak=peak())
if __name__=='__main__':
    data={}
    for path in [base(42),base(37),f10()]:
        data[path.name]=optimize(path)
        dump('lambda_retraction.json',data)
