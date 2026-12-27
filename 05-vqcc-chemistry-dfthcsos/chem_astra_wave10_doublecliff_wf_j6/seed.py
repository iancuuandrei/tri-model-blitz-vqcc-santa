# SPDX-License-Identifier: Apache-2.0
"""Cold signed pivot/cluster seed. Adapted from the grouped pivots in math27/initialize.py.
Apply a SIGNED spectral fit to each block, with neither PSD clipping of the
target nor clipping/squaring of any learned coefficient.
"""
from raw import *
import time
from scipy.fft import dct
from dual import makeY

def initialize(M,R=9,B=127,C=45):
    K=R*C
    L=np.zeros((K,len(i)))
    d=M.diagonal().copy()
    for k in range(K):
        pos=d.argmax()
        assert d[pos]>1e-12
        L[k]=(M[pos]-L[:k,pos]@L[:k])/np.sqrt(d[pos])
        d-=L[k]**2
    mats=unpack(L)
    t=np.trace(mats,axis1=-1,axis2=-2)
    L*=np.where(t<0,-1.,1.)[:,None]
    prof=(mats**2).sum(-1)
    prof/=np.linalg.norm(prof,axis=1,keepdims=True)
    order=np.argsort(-np.linalg.norm(L,axis=1))
    top=order[:12*R]
    center=[prof[order[0]]]
    for _ in range(R-1):
        center.append(prof[top[(prof[top]@np.array(center).T).max(1).argmin()]])
    for _ in range(12):
        sim=prof@np.array(center).T
        groups=[[]for _ in range(R)]
        for kk in order:
            for g in np.argsort(-sim[kk]):
                if len(groups[g])<C:
                    groups[g].append(kk);break
        center=prof[np.array(groups)].mean(1)
        center/=np.linalg.norm(center,axis=1,keepdims=True)
    out=[];obs=[];basis=[]
    print('pivot residual',np.linalg.norm(L.T@L-M),flush=True)
    for r,idx in enumerate(groups):
        Y=L[idx]
        tr=abs(t[idx])
        # Exact orthogonal mixing, starting with equal trace magnitude.
        v=tr/np.linalg.norm(tr); v[0]-=1
        H=np.eye(C)-2*np.outer(v,v)/(v@v)
        Q=dct(H,type=2,norm="ortho",axis=0)
        # Improve conditioning using negative eigenvalue energy on the
        # orthogonal group. Keep all eigenvalues for the actual regression.
        for j0 in range(7):
            Z=Q@Y
            ev,V=np.linalg.eigh(unpack(Z))
            if j0==6:break
            neg=pack((V*np.minimum(0.,ev)[:,None])@V.transpose(0,2,1))
            p,_,q=np.linalg.svd((Z-neg)@Y.T)
            Q=p@q
        sx=np.where(np.arange(C)%2==r%2,-1.,1.)
        Z=Z*sx[:,None]
        # Dictionary with no duplicate principal directions. Signed ridge
        # regression also uses all indefinite components of the target.
        candidates=V.transpose(0,2,1).reshape(-1,n)[np.argsort(-abs(ev.ravel()))]
        chosen=np.empty((B,n))
        count=0
        for vec in candidates:
            if count and np.max(np.abs(chosen[:count]@vec))>.962:continue
            chosen[count]=vec;count+=1
            if count==B:break
        assert count==B
        P=chosen[:,i]*chosen[:,j]*fac
        W=np.linalg.solve(P@P.T+.05*np.eye(B),P@Z.T)
        print('block',r,'F',np.linalg.norm(Z),'trace',np.linalg.norm(tr),'W',np.linalg.norm(W),'negative',np.mean(W<0),'fit',np.linalg.norm(W.T@P-Z),flush=True)
        out.append(chosen);obs.append(W);basis.append(Z)
    U,W,Z=map(np.array,(out,obs,basis))
    return U,W,Z
if __name__=="__main__":
    m=np.load('reference.npz')['v']
    U,W,Z=initialize(m)
    y=makeY(U,W)
    print('start',np.linalg.norm(y.T@y-m),np.linalg.norm(W),abs(W).sum(),flush=True)
    np.savez('cold.npz',V=U,W=W,Z=Z)
