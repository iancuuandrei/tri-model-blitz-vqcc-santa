# SPDX-License-Identifier: Apache-2.0
from measure import *
# Variable projection for the leading weighted mode regression. Exact LS at
# anchors, nonlinear coordinate steps with fixed coefficients in between.
def fit(U,Z):
    F=proj(U);G=(U@U.T)**2
    L=np.linalg.cholesky(G);del G
    c=np.ascontiguousarray(F@Z.T)
    for trans in (111,112):
        trsm(101,141,122,trans,131,*c.shape,1.,L.ctypes.data,len(U),c.ctypes.data,c.shape[1])
    del L
    z=Z-c.T@F
    return c,z
def sweep(U,e,w,bits,c,Z,lo,cut,step,rng):
    # Refit an atom to H = current projector + step * weighted error.
    # Up to 48 atoms per block. Feed accepted updates into later fields.
    order=rng.permutation(np.arange(lo,len(U)))
    changes=0
    for j in range(0,len(order),48):
        ix=order[j:j+48];a=c[ix];g=a@a.T
        h=a@Z
        deltap=np.zeros_like(h)
        for l,k in enumerate(ix):
            u=U[k]
            row=h[l]*(step/g[l,l])
            A=unpack(row)+np.outer(u,u)
            old=u@A@u
            v=solve(e,A,w=w[k],bits=bits,sweeps=3,ab=0)[1]
            score=v@A@v
            if (k>=cut or score>old+1.e-13):
                t=np.linalg.eigh(A)[1][:,-1]
                v2=solve(e,A,v=t,bits=bits,sweeps=3,ab=0)[1]
                if v2@A@v2>score:v=v2;score=v2@A@v2
            if score>old+1e-14:
                changes+=1
                dp=(v[I]*v[J]-u[I]*u[J])*S
                deltap[l]=dp
                U[k]=v
                if l+1<len(ix):rank1(h[l+1:],np.ascontiguousarray(g[l+1:,l]),dp)
        Z-=a.T@deltap
    return changes
def refine(src,name,D,lo,cut,epochs,first=1.,K=384):
    e,w,bits,U=get(src);U=U[:D].copy();w=w[:D].copy();Z=modes(K)
    rng=np.random.default_rng(107);history=[]
    c,z=fit(U,Z)
    val=float(np.linalg.norm(z)*1e3)
    log(name,'initial',val)
    best=val
    for ep in range(epochs):
        step=first*(1. if ep%4!=3 else .85)
        V=U.copy();n=sweep(V,e,w,bits,c,z,lo,cut,step,rng)
        oldval=float(np.linalg.norm(z)*1e3)
        newc,newz=fit(V,Z)
        val=float(np.linalg.norm(newz)*1e3)
        log(name,ep,step,n,oldval,val)
        history.append([ep,step,n,oldval,val])
        if val<best:
            U=V;best=val;c=newc;z=newz
            w=canon(e,U,bits)
            np.savez(name+'.npz',tree_edges=e,words2=w,bits=bits)
        else:
            c,z=fit(U,Z);first=1.+(first-1.)*.6
        save(name+'.json',dict(method='native_column_refit',src=src,K=K,cut=cut,lo=lo,D=D,history=history,peak_bytes=peak()))
    del c,z,newc,newz,Z
    measure(name)
if __name__=='__main__':
    refine(*sys.argv[1:3],*map(int,sys.argv[3:7]),float(sys.argv[7]))

