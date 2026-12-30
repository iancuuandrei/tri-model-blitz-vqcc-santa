# SPDX-License-Identifier: Apache-2.0
"""A posteriori lower bounds at fixed Gram or fixed weights, including gap.
No convergence assumption is needed. The saved Z matrices are feasible witnesses.
"""
from floor88 import *
F=-g0;G=FLOOR
def cert(Y,w,t,weight,Z,steps):
    radius=2/t
    b=h0();v=b[ii,jj]*fac;W=w.sum(1).ravel();L=abs(w).sum(1).ravel()
    if not weight:W*=0.;L*=0.
    def project(x):
        e,A=np.linalg.eigh(unpack(x));z=(A*e.clip(-2+1e-10,radius-1e-10))@A.T
        return z[ii,jj]*fac
    def evaldual(z,gradient):
        y=Y@z
        u=y+(1-1/t)*W
        opt=np.sign(u)*np.maximum(abs(u)-L/t,0)-W
        if gradient:return v-opt@Y
        # The omitted lower-bound term in the Gram-only case is nonnegative.
        tax=.5*((L+abs(opt+W))**2-opt**2).sum()
        if not weight:tax=0.
        D=g0-G+z@v+.5*opt@opt-opt@y+tax/t
        return t*D
    z=project(Z);last=z.copy()
    for i in range(steps):
        g=evaldual(z,True)
        x=project(z+g/7.6)
        k=i/(i+3) if (z-x)@(x-last)<=0 else 0.
        z=x+k*(x-last)
        last=x
    vals=np.linalg.eigvalsh(unpack(last))
    assert vals.min()>=-2 and vals.max()<=radius
    gain=evaldual(last,False)
    return last,gain,float(np.sqrt(G*(F+max(0,gain-1e-8))))
def run():
    out={};mats={}
    for path in (f10(),base(37),base(42)):
        t,q,w,o=from_archive(path);u=decode(q[N:],t)
        Y=tensor(u,w);e,V=np.linalg.eigh(hprime(u,w,o))
        cand={}
        for flag in [False,True]:
            z=(-2*V*(e<0))@V.T;z=z[ii,jj]*fac
            best=-1e30;curve=[]
            for j,a in enumerate((F/G,64.,24.,10.,4.,1.5,.5)):
                z,gain,lower=cert(Y,w,a,flag,z,320 if j==0 else 85)
                curve.append((a,gain,lower))
                if gain>best:best=gain;sol=z.copy();at=a
            z,gain,lower=cert(Y,w,at,flag,sol,580)
            if gain<best:z,gain,lower=cert(Y,w,at,flag,sol,0)
            tag='weights' if flag else 'gram'
            key=path.stem+'_'+tag
            lam=read('baseline.json')[path.name]['metrics']['lambda_eff']
            assert lower<=lam+1e-8
            cand[tag]=dict(multiplier=at,dual_gain=gain,lower=lower,observed=lam,room=lam-lower,curve=curve)
            mats[key]=z
            print(path.name,tag,at,gain,lower,lam-lower,flush=True)
        out[path.name]=cand;dump('dual_bounds.json',out);np.savez('dual_certificates.npz',**mats)
if __name__=='__main__':run()
