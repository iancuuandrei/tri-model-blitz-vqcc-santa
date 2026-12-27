# SPDX-License-Identifier: Apache-2.0
"""Fixed absorbed shift refit. Adapt #37 cpu_long with smooth L1 continuation."""
from evaluate import *
from scipy.optimize import minimize
from frontier import align
from hashlib import sha256
def invroot(A,eps):
    d,V=np.linalg.eigh(A)
    return (V*(1./np.sqrt(d+eps))[:,None,:])@V.transpose(0,2,1)
def fit(src,dst,goal=.01997,dense=False):
    z=dict(np.load(src+'.npz',allow_pickle=False))
    U=z['U'];old=z['W'];W=old.copy();O=z['H2_I']-W.sum(1)
    f=np.load('reference.npz')
    M=f['v'];A=f['a'];G=float(f['g0'])
    R,B,C=W.shape
    P=U[:,:,i]*U[:,:,j]*fac
    PP=P.reshape(R*B,-1)
    K=(PP@PP.T).reshape(R,B,R,B).transpose(0,2,1,3).copy()
    KT=K.transpose(0,1,3,2)
    D=old@old.transpose(0,2,1)
    Y=makeY(U,old);E=Y.T@Y-M
    Z=(P@E)@P.transpose(0,2,1)
    p=O/np.linalg.norm(O,axis=1,keepdims=True)
    mask=np.eye(C)[None]-p[:,:,None]*p[:,None,:]
    J=K[np.arange(R),np.arange(R)]
    left=invroot(J,.009)
    right=mask@invroot(mask@W.transpose(0,2,1)@J@W@mask,.00036)@mask
    def transform(A):return left@A.reshape(W.shape)@right
    stats=[]
    start=time.monotonic();best=1.e10
    V=math.reconstruct_u_vectors(z['angle_words'][:76]/64,z['tree_edges'])
    def test(w,mu,tau,steps):
        nonlocal best
        a,b=align(w,O,95)
        assert np.max(abs(a@b[...,None]-old@O[...,None]))<1e-10
        Y=makeY(U,a)
        H=A-unpack(b.ravel()@Y)
        rec=metrics(H,G,a,b,V,np.linalg.norm(Y.T@Y-M))
        rec.update(mu=mu,tau=tau,steps=steps)
        print(dst,rec,round(time.monotonic()-start,1),flush=True)
        stats.append(rec)
        if rec['error_2']<goal and rec['pass_metrics'] and rec['lambda_eff']<best:
            best=rec['lambda_eff']
            z['W']=a;z['H2_I']=b+a.sum(1)
            np.savez(dst+'.npz',**z)
            rec['sha256']=sha256(Path(dst+'.npz').read_bytes()).hexdigest()
        Path(dst+'.json').write_text(json.dumps(stats,indent=2))
        return rec['error_2']
    test(W,0,0,0)
    stages=[(1.8e-7,1.3e-5,200),(4.e-7,2.e-6,295),(8.e-7,6.e-7,325),(1.6e-6,2.e-7,340),(3.8e-6,1.e-7,375),(1.3e-5,8.e-8,400)]
    if dense:stages=[(2.e-8,1.e-5,135),(7.e-8,4.e-6,165)]+stages
    for kappa,tau,count in stages:
        def fg(x):
            w=W+transform(x)
            diff=w@w.transpose(0,2,1)-D
            response=(K@diff[None]@KT).sum(1)
            grad=(response+Z)@w
            loss=.25*((response+2*Z)*diff).sum()
            aw=np.sqrt(w*w+tau*tau)
            s=w.sum(1,keepdims=True)+O[:,None,:]
            ab=np.sqrt(s*s+tau*tau)
            amount=(aw-tau).sum(1,keepdims=True)+(ab-tau)
            pen=(amount**2).sum()/4.
            add=.5*kappa*amount*(w/aw+s/ab)
            return (loss+kappa*pen)*1e6,transform(grad+add).ravel()*1e6
        opt=minimize(fg,np.zeros(W.size),jac=True,method='L-BFGS-B',options=dict(maxiter=count,maxcor=14,ftol=1.e-14))
        nxt=W+transform(opt.x)
        if test(nxt,kappa,tau,int(opt.nit))>goal:
            lo,hi=0.,1.
            for k in range(9):
                mid=(lo+hi)*.5
                q=W+mid*(nxt-W)
                y=makeY(U,q)
                if np.linalg.norm(y.T@y-M)<goal:lo=mid
                else:hi=mid
            if lo>0:test(W+lo*(nxt-W),kappa,tau,-1)
            break
        W=nxt
if __name__=='__main__':fit(*sys.argv[1:])
