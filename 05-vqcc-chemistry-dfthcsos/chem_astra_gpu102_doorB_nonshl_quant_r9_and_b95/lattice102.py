# SPDX-License-Identifier: Apache-2.0
"""All-angle chart solver, with a curved metric for the lattice term. Angles in radians."""
from device92 import *
from apex import dm,STEP,angles,splitmass,json,words
import math
def chart_cost(theta,w,e,sub):
    u=dm.reconstruct_u_vectors(theta/np.pi,e).reshape(*w.shape[:2],N)
    k=(u@u.transpose(0,2,1))**2
    g=w.transpose(0,2,1)@k@w
    mass=np.einsum('ijk,ijk->ij',w@g,w).reshape(-1,1)
    return np.maximum(mass,0)*(u.reshape(-1,N)**2@sub.T)
class Lattice(Engine):
    def __init__(self,*args):
        super().__init__(*args)
        self.next_dual=10**9
        self.setmode(True)
        self.coef=t.zeros_like(self.diag)
        self.center=t.zeros_like(self.coef)
        self.prox=False
    def penalty(self,x):
        a,_=self.split(x)
        if self.prox:
            d=a-self.center
            return (self.coef*d.square()).sum(),2*self.coef*d
        return (self.coef*(64*a).sin().square()).sum()/4096.,self.coef*(128*a).sin()/64.
    def full(self,x):
        f,err=super().full(x)
        return f+float(self.penalty(x)[0]),err
    def fg(self):
        info,g,d=super().fg()
        f,h=self.penalty(self.trial)
        info[0].add_(f)
        self.split(g)[0].add_(h)
        return info,g,d+self.coef
    def refresh_metric(self,d):
        super().refresh_metric(d)
        # Keep tiny near-zero branches mobile without an ill-conditioned pull on other words.
        self.diag.copy_(.5/t.maximum(d,1.e-10*d.max().clamp(min=1e-14)))
def seed(raw,native,log,source,tree,cls=Lattice):
    pin=json.loads((HERE/'pins.json').read_text())
    assert pin['cache']==digest(CACHE)
    folder=HERE/'inputs'/source
    if not folder.exists(): folder=HERE/'runs'/source
    assert digest(folder/'state.json')==json.loads((folder/'cpu.json').read_text())['state_sha256']
    z=states.read(folder)
    u,w,tie=z['u'],z['w'],z['tie']
    apex.B=w.shape[1]
    if tree=='refined':
        f=HERE/'inputs/refined.npy'
        assert source=='r9' and digest(f)==pin['inputs']['refined.npy']['sha256']
        e=np.load(f)
    else:
        assert tree=='native'
        e=z['edges']
    th=angles(u,e)
    assert np.abs(dm.reconstruct_u_vectors(th/np.pi,e)-u).max()<2e-12
    eng=cls(raw,tie,e,w.shape[-1],native,log)
    h=chart_cost(th,w,e,splitmass(e))
    log('seed',stage=True,source=source,tree=tree,shape=w.shape,words=th.size,quantiles=np.quantile(h,[0,.1,.5,.9,.99,.999,.9999,1]),diagonal_mHa2=h.sum()*1.e6*STEP**2/3)
    return eng,th,w,e
def snapshot(log,eng,th,w,e,name='snap'):
    # No clamps. This is a true 128-word round, with projective gauge set on CPU.
    q=words(th)
    rows=dm.reconstruct_u_vectors(q.astype(float)/64,e)
    y=apex.tensor(rows,w,eng.tie)
    err=1000*np.linalg.norm(y.T@y-eng.raw.M)
    dest=log.path/(name+'.npz')
    np.savez(dest,q=q,w=w,e=e)
    log('snap',stage=True,seed_e2=err,sha256=digest(dest),name=name)
    return err
def run(log,raw,native,method,source,tree,ns,inner):
    eng,th,w,e=seed(raw,native,log,source,tree)
    sub=splitmass(e)
    mask=np.zeros_like(th,bool)
    h0=chart_cost(th,w,e,sub)
    hmax=h0.max()
    prev=words(th)
    ledger=[]
    for i in range(ns+1):
        frac=i/ns
        h=chart_cost(th,w,e,sub)
        if method=='uniform':
            rate=0. if i==0 else np.geomspace(1.e-6,32.,ns)[i-1]
            coeff=hmax*rate*np.ones_like(h)
        elif method=='weighted':
            # Continuously move the curvature threshold down through the entire tree.
            # All coordinates have a finite penalty and stay active in the Jacobian.
            rate=10.**(-6.+16.*frac)
            coeff=h*(rate*h/hmax/(1.+rate*h/(3.*hmax)))
            if i==0: coeff[:]=0
            if i==ns: coeff=24*h
        elif method=='slow':
            cut=np.exp(np.interp(frac,[0,.08,.28,.59,.78,.92,1],np.log([4.,.6,.06,.003,.0003,.00001,1.e-9])))*hmax
            ratio=h/(h+cut)
            coeff=5*h*ratio**4
            rate=cut
            if i==0: coeff[:]=0
            if i==ns: coeff=32*h
        else: raise ValueError(method)
        eng.coef.copy_(gpu(coeff))
        n=inner if i else min(inner,50)
        th,w,it=eng.solve(th,w,n,method,locked=mask,beta=1e-5,check=i==1)
        assert eng.free.all() and np.isfinite(th).all()
        dist=np.abs(th/STEP-np.rint(th/STEP))
        q=words(th)
        rec=dict(iteration=i,rate=rate,steps=it,fit_mHa=eng.full(eng.x)[1],changed=int((prev!=q).sum()),rms_tick=np.sqrt(np.mean(dist**2)),diag_remaining_mHa2=4.e6*np.sum(h*(STEP*dist)**2))
        prev=q
        ledger.append(rec)
        if i%max(1,ns//14)==0 or i==ns:log('anneal',stage=True,**rec)
    err=snapshot(log,eng,th,w,e)
    return dict(method=method,source=source,tree=tree,ns=ns,inner=inner,ledger=ledger,snap_mHa=err,evals=eng.calls,drift=eng.drift)
if __name__=='__main__':job(sys.argv[1],run,*sys.argv[2:5],int(sys.argv[5]),int(sys.argv[6]))
