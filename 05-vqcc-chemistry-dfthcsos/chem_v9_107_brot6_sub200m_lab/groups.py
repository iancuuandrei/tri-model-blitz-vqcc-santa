# SPDX-License-Identifier: Apache-2.0
from measure import *
# All nonlinear atoms are locked here. Whiten each individual group,
# then exactly solve the conditional covariance on every block.
jobs=[(67,15,5),(68,15,5),(36,31,18),(9,127,48),(28,47,18),(11,127,42),
      (15,95,29),(24,63,24),(28,63,24),(15,127,32),(15,128,32),(128,15,6)]
def prepare(U,R,B):
    F=proj(U);Gm=F.reshape(R,B,P)
    L=np.linalg.cholesky(Gm@Gm.transpose(0,2,1))
    Li=np.linalg.inv(L)
    for i in range(R):Gm[i]=Li[i]@Gm[i]
    H=np.empty((R,B,B));M=matrix();norm=float(np.vdot(M,M))
    for j in range(R):
        h=(Gm[j]@M)@Gm[j].T
        H[j]=(h+h.T)*.5
    del M
    G=F@F.T
    return G,H,Li,norm
def action(g,K):
    r,b,_=K.shape
    a=(K@g.T.reshape(r,b,b)).reshape(r*b,b)
    return g@a
def normal(G,K):
    r,b,_=K.shape
    return np.stack([action(g,K) for g in G.reshape(r,b,-1)])
def variance(M2,H,K,G):
    diff=H-normal(G,K)
    return float(M2-np.vdot(K,H+diff))
def cg(G,H,M2,n):
    K=np.zeros_like(H);P=H.copy();r=H.copy();rr=np.vdot(r,r)
    for i in range(n):
        a=normal(G,P);alpha=rr/np.vdot(a,P)
        K+=alpha*P;r-=alpha*a
        rr1=np.vdot(r,r)
        if rr1<1.e-23:break
        P=r+rr1/rr*P;rr=rr1
    return dict(signed_relaxed_mHa=float(1000*np.sqrt(variance(M2,H,K,G))),iterations=i+1,
                absolute_normal_residual=float(np.linalg.norm(H-normal(G,K))))
def replay(U,w):
    R,B,C=w.shape
    X=proj(U).reshape(R,B,P)
    Y=(w.transpose(0,2,1)@X).reshape(R*C,P)
    del X
    M=matrix();loss=0.
    for i in range(0,P,96):
        z=Y[:,i:i+96].T@Y-M[i:i+96]
        loss+=np.vdot(z,z)
    return float(np.sqrt(loss)*1000)
def run(r,b,c,src=None,sweeps=6,signed=0):
    D=r*b;src=src or 'd'+str(D)
    e,w,bits,U=get(src);U=U[:D];w=w[:D]
    assert bits==6 and len(U)==D
    G,H,Li,norm=prepare(U,r,b)
    K=np.zeros_like(H);roots=np.empty((r,b,c));history=[]
    for ep in range(sweeps):
        for j,g in enumerate(G.reshape(r,b,-1)):
            a=H[j]+K[j]-action(g,K)
            d,V=np.linalg.eigh((a+a.T)*.5)
            roots[j]=V[:,-c:]*np.sqrt(np.maximum(0,d[-c:]))
            K[j]=roots[j]@roots[j].T
        val=float(1000*np.sqrt(variance(norm,H,K,G)))
        if ep:assert val<=history[-1]+1.e-7
        history.append(val)
    coeff=Li.transpose(0,2,1)@roots
    stats=cg(G,H,norm,signed) if signed else {}
    del G,H,K,Li
    actual=replay(U,coeff)
    assert abs(actual-val)<1.e-5,(actual,val)
    out='g'+str(r)+'_'+str(b)+'_'+str(c)+'_'+src
    np.savez(out+'.npz',tree_edges=e,words2=w,w_b_rho_c=coeff,bits=bits)
    stats.update(R=r,B=b,C=c,D=D,source=src,psd_mHa=actual,psd_history=history,
                 name=out,sha256=sha(out+'.npz'),peak_bytes=peak())
    log(stats);save(out+'.json',stats)
    return stats
if __name__=='__main__':
    for j in jobs:
        run(*j,sweeps=8 if j[1]<50 else 4,signed=48 if j[1]<50 else 0)

