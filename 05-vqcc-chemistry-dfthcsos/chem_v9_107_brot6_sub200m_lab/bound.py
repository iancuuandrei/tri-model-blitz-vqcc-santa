# SPDX-License-Identifier: Apache-2.0
from groups import *
# Relax the groups into two supergroups. In principal-vector coordinates
# the Gram on each (i,j) coefficient pair is [[1,t],[t,1]], t=s_i*s_j.
def bound(name,b,r):
    e,w,bits,U=get(name)
    assert len(U)==r*b
    n=(r//2)*b
    A=white(U[:n]);B=white(U[n:])
    L,s,V=np.linalg.svd(A@B.T,full_matrices=False)
    assert s.max()<1-1.e-10
    M=matrix()
    def h(X):
        G=np.empty((len(X),len(X)))
        for i in range(0,len(X),96):G[i:i+96]=(X[i:i+96]@M)@X.T
        return G
    g=h(A);k=h(B)
    norm=np.vdot(M,M);del M,A,B
    u=L.T@g@L;v=V@k@V.T
    t=np.outer(s,s)
    # Represent all of the larger span first, then orthogonalize the smaller.
    loss=norm-np.vdot(k,k)-np.sum((u-t*v)**2/(1.-t*t))
    q1=(u-t*v)/(1.-t*t);q2=v-t*q1
    check=norm-np.vdot(g,g)-np.vdot(k,k)+np.vdot(v,v)-np.sum((v-t*u)**2/(1.-t*t))
    assert abs(loss-check)<1.e-9
    rec=dict(name=name,B=b,R=r,split=r//2,largest_cosine=float(s.max()),
             normal_residual=float(max(abs(u-q1-t*q2).max(),abs(v-q2-t*q1).max())),
             two_supergroups_signed_floor_mHa=float(1000*np.sqrt(loss)),peak_bytes=peak())
    log(rec);save('lower_'+name+'.json',rec)
if __name__=='__main__':
    for job in sys.argv[1:]:
        name,r,b=job.split(':');bound(name,int(b),int(r))

