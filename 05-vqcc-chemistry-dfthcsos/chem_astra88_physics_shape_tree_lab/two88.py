# SPDX-License-Identifier: Apache-2.0
"""Bounded stiffness-first hard locking with a coupled tangent approximation.
Every retained end point gets a full unmodified chemistry evaluation.
"""
from one88 import *
from atlas88 import g0
def coupled_shl(u,w,t,bits,waves=14,inner=6):
    # First term of the tangent residual Gram. Retains correlations between
    # every pair of rows, including rows in different rho blocks.
    h,v=energies(u,w);rn=np.sqrt(np.maximum(h,1e-20))
    Y=tensor(u,w);r,b,c=w.shape
    L=(w@Y.reshape(r,c,D)).reshape(-1,D)
    A=L@L.T;del Y,L
    A*=u@u.T
    assert np.max(abs(np.diag(A)-h))<1e-9
    frame=One(np.eye(76),t,bits)
    th=chart(u,t);m=np.zeros_like(th,bool);d=frame.delta;trace=[]
    def fg(y):
        x,amp,a,b=frame.fw(th+sc*y.reshape(th.shape))
        z=x-u
        g=A@z
        f=.5*np.vdot(g,z)
        grad=frame.reverse(g,amp,a,b)
        return f,(grad*sc).ravel()
    for count in np.unique(np.rint(np.geomspace(.003*th.size,th.size,waves)).astype(int)):
        x,amp,_,_=frame.fw(th)
        snap=d*np.rint(th/d)
        scale=rn[:,None]*abs(amp)
        importance=scale**2*(1.025-2*abs(snap-th)/d)**.64
        importance[m]=-1.
        take=count-m.sum()
        m.ravel()[np.argpartition(-importance.ravel(),take-1)[:take]]=True
        th[m]=snap[m]
        if count<th.size:
            sc=np.where(m,0.,1/np.maximum(scale,5.e-6))
            res=minimize(fg,np.zeros(th.size),jac=True,method='L-BFGS-B',options=dict(maxiter=inner,maxcor=5,ftol=1.e-14,gtol=1.e-9,maxls=10))
            th+=sc*res.x.reshape(th.shape)
            trace.append(dict(locked=count,nfev=res.nfev,merit=res.fun))
    return np.rint(th/d).astype('i4')%(1<<bits),trace
def refit(u,w,sweeps=15):
    # K_ij = <p_i,p_j>, and local T=P_i M P_i^T. Whiten K_ii once.
    r,b,c=w.shape;old=w
    K=((u@u.T)**2).reshape(r,b,r,b).transpose(0,2,1,3)
    M=target();B=[];T=[]
    for i,ui in enumerate(u.reshape(r,b,N)):
        p=pack(ui)
        T.append((p@M)@p.T)
        e,V=np.linalg.eigh(K[i,i]);match=e>max(e)*1e-11
        B.append(V[:,match]/np.sqrt(e[match]))
    del M
    w=w.copy();tr=[]
    for k in range(sweeps):
        for i in range(r):
            D0=B[i]
            A=K[i]@w;A[i]=0
            G=T[i]-(A@A.transpose(0,2,1)).sum(0)
            H=D0.T@G@D0
            e,V=np.linalg.eigh(.5*(H+H.T))
            new=D0@(V[:,-c:]*np.sqrt(e[-c:].clip(0)))
            if new.shape[1]<c:new=np.pad(new,((0,0),(0,c-new.shape[1])))
            L,_,Rt=np.linalg.svd(new.T@K[i,i]@old[i])
            w[i]=new@(L@Rt)
        if k in (0,3,sweeps-1):tr.append([k+1,error(u,w)])
    return w,tr
def h0():
    return np.load('small.npz')['h1_thc']-56.5*S+beta*np.eye(N)
def unpack(v):
    x=np.zeros((N,N));x[ii,jj]=x[jj,ii]=v/fac
    return x
def newoffsets(u,w,o):
    # For a fixed two-body Gram minimize the gap over offsets. On a near
    # degenerate branch use the smooth positive-part function.
    Y=tensor(u,w);H=h0()
    def f(z):
        d,V=np.linalg.eigh(H-unpack(z@Y));a=np.hypot(d,1e-6)
        g=(V*(d/a-1))@V.T
        return float(g0+.5*z@z+np.sum(a-d)),z-Y@(g[ii,jj]*fac)
    a=minimize(f,o.ravel(),method='L-BFGS-B',jac=True,options=dict(maxiter=90,maxcor=12,gtol=1.e-8,ftol=1.e-14))
    z=a.x
    def gap(z):
        ev=np.linalg.eigvalsh(H-unpack(z@Y))
        return g0+np.sum(abs(ev)-ev)+.5*z@z
    start=gap(z)
    if start<3.914912:
        left=0.;right=1.
        for _ in range(49):
            mid=(left+right)*.5
            if gap(z*mid)>3.914912:left=mid
            else:right=mid
        z=z*mid
    return z.reshape(o.shape),dict(min_gap_found=start,achieved_gap=gap(z),niter=a.nit)
def unrestricted_floor(u):
    # Restrict the left side to the complement of the full projector row span.
    # This applies even when every rho and the PSD constraints are relaxed.
    P=pack(u);M=target()
    eig,V=np.linalg.eigh(P@P.T)
    if eig.min()<1.e-10:return None
    Q=(V.T@P)/np.sqrt(eig[:,None])
    del P,V
    E=Q@M
    G=E@Q.T
    total=np.linalg.norm(np.load('spectrum.npy'))**2
    return float(1000*np.sqrt(max(0,total-np.vdot(G,G))))
def experiment(c,bits,name,ref):
    t=np.load(TREE) if name=='tree79' else np.load('trees/sixbit.npy') if name=='sixbit' else np.load('optimal_'+name+'_tree.npy')
    u,w,o=continuous(c)
    h=hprime(u,w,o)
    raw=words(np.vstack([np.linalg.eigh(h)[1].T,u]),t,bits)
    r=metric(t,raw,w,o,bits,ref)
    print(c,bits,name,'raw',r['error_2']*1000,flush=True)
    q,tr=coupled_shl(u,w,t,bits)
    xx=decode(q,t,bits)
    locked=error(xx,w)
    wf,steps=refit(xx,w)
    of,offset=newoffsets(xx,wf,o)
    h=hprime(xx,wf,of)
    model=One(h,t,bits)
    q1,_=model.shl(15,10)
    q1,st=model.polish(q1,6)
    qf=np.vstack([q1,q]).astype('u1')
    met=metric(t,qf,wf,of,bits,ref)
    assert abs(met['error_2']*1000-steps[-1][1])<1e-7
    path='shl_'+str(c)+'_'+str(bits)+'_'+name+'.npz'
    np.savez(path,angle_words=qf,tree_edges=t,U=xx.reshape(11,127,76),W=wf,H2_I=of+wf.sum(1),**fixed)
    out=dict(c=c,bits=bits,tree=name,raw=r,tangent=tr,locked_mHa=locked,refit=steps,offset=offset,one_polish=st,official=met,archive=path,sha=sha(path),peak=peak())
    if bits==6 or name=='lowquant':out['fixed_U_unrestricted_mHa']=unrestricted_floor(xx)
    dump(path[:-4]+'.json',out)
    print(c,bits,name,'SHL',locked,steps,met,flush=True)
    return out
def main():
    ref=reference()
    tasks=[(42,6,'sixbit'),(42,7,'lowquant'),(37,7,'lowquant'),(42,7,'tree79'),(37,7,'tree79'),(42,7,'stiffness'),(37,7,'stiffness'),(37,6,'sixbit')]
    for c,bits,tree in tasks:
        if not Path(f'shl_{c}_{bits}_{tree}.json').exists():experiment(c,bits,tree,ref)
if __name__=='__main__':main()
