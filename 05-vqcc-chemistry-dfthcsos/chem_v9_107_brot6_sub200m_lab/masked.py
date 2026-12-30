# SPDX-License-Identifier: Apache-2.0
from refine import *
dll=ct.CDLL(str(ROOT/'masked.dll'))
maskopt=dll.masked
maskopt.argtypes=[ct.c_int]*2+[ct.c_void_p]*5
def optimize(e,A,B,w,bits=6,sweep=4):
    u=np.empty(76);w=w.astype(np.int32)
    assert e.flags.c_contiguous and A.flags.c_contiguous and B.flags.c_contiguous
    maskopt(bits,sweep,e.ctypes.data,A.ctypes.data,B.ctypes.data,w.ctypes.data,u.ctypes.data)
    return u
def mask(U,cut):
    keep=np.ones(P,bool)
    for i in range(cut):
        ix=np.flatnonzero(abs(U[i,I]*U[i,J])>1.e-10)
        assert keep[ix].sum()==1
        keep[ix]=False
    B=np.zeros((N,N));B[I[keep],J[keep]]=B[J[keep],I[keep]]=1.
    return keep,B
def fit2(F,Z):
    L=np.linalg.cholesky(F@F.T)
    c=np.ascontiguousarray(F@Z.T)
    for trans in (111,112):
        trsm(101,141,122,trans,131,*c.shape,1.,L.ctypes.data,len(F),c.ctypes.data,c.shape[1])
    return c,Z-c.T@F
def train(src,name,D,cut,epochs,step=1.5,K=384):
    e,w,bits,U=get(src);U=U[:D].copy();w=w[:D].copy();keep,B=mask(U,cut)
    X,Y,S0=I[keep],J[keep],S[keep]
    Z=np.ascontiguousarray(modes(K)[:,keep])
    rng=np.random.default_rng(108)
    F=np.ascontiguousarray((U[cut:,X]*U[cut:,Y])*S0)
    c,z=fit2(F,Z);best=float(np.linalg.norm(z)*1e3)
    log(name,'initial',best)
    history=[]
    for ep in range(epochs):
        s=step if ep%4!=3 else 1.
        V=U.copy();Fp=F.copy();nc=0
        order=rng.permutation(len(F))
        for j in range(0,len(order),48):
            ix=order[j:j+48];a=c[ix];g=a@a.T;h=a@z
            delta=np.zeros_like(h)
            for l,k in enumerate(ix):
                row=h[l]*(s/g[l,l])+F[k]
                A=np.zeros((N,N));A[X,Y]=A[Y,X]=row/S0
                v=optimize(e,A,B,w[cut+k],bits)
                p=(v[X]*v[Y])*S0
                gamma=(row@p)/(p@p)
                if (row@p)*gamma>(row@F[k])**2/(F[k]@F[k])+1.e-15:
                    V[cut+k]=v;Fp[k]=p;nc+=1;dp=gamma*p-F[k];delta[l]=dp
                    if l+1<len(ix):rank1(h[l+1:],np.ascontiguousarray(g[l+1:,l]),dp)
            z-=a.T@delta
        oldval=float(np.linalg.norm(z)*1e3)
        cp,zp=fit2(Fp,Z)
        val=float(np.linalg.norm(zp)*1e3)
        log(name,ep,s,nc,oldval,val);history.append([ep,s,nc,oldval,val])
        if val<best:
            U=V;best=val;c=cp;z=zp;F=Fp
            w[cut:]=canon(e,U[cut:],bits)
            np.savez(name+'.npz',tree_edges=e,words2=w,bits=bits)
        else:
            c,z=fit2(F,Z);step=1.+(step-1.)*.5
        save(name+'.json',dict(method='masked_native_refit',src=src,K=K,cut=cut,D=D,history=history,peak_bytes=peak()))
    del c,z,F,Z,Fp,cp,zp
    measure(name)
def check():
    rng=np.random.default_rng(1)
    e,w,b,U=get('h1150');_,B=mask(U,1150)
    for i in range(3):
        A=rng.normal(size=(76,76))*B;A+=A.T
        v=optimize(e,A,B,w[-1-i],6,30)
        ww=canon(e,v[None],6)[0]
        a=np.tile(ww,(75,64,1)); a[np.arange(75),:,np.arange(75)]=np.arange(64)
        T=decode(e,a.reshape(-1,75));h=T*T
        val=(v@A@v)**2/((v*v)@B@(v*v))
        den=np.einsum('ij,ij->i',h@B,h)
        alt=np.einsum('ij,ij->i',T@A,T)**2/np.maximum(den,1.e-6)
        log('maskcheck',val,alt.max())
        assert abs(val-alt.max())<1.e-8
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:train(*sys.argv[1:3],*map(int,sys.argv[3:6]),float(sys.argv[6]))

