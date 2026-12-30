# SPDX-License-Identifier: Apache-2.0
# Colab V8 subset of #90
from apex import np,proj,layout,D,tensor
from scipy.linalg import solve_triangular, orthogonal_procrustes, qr
def score(raw,u,w,tie):
    y=tensor(u,w,tie)
    return 1000*np.linalg.norm(y.T@y-raw.M)
def reduce_vectors(raw,u,w,c,log,sweeps=12):
    r,b,_=w.shape
    p=proj(u).reshape(r,b,D)
    L=np.linalg.cholesky(p@p.transpose(0,2,1))
    q=np.concatenate([solve_triangular(l,v,lower=True,check_finite=False) for l,v in zip(L,p)])
    cross=(q@q.T).reshape(r,b,r,b).transpose(0,2,1,3)
    target=np.array([(z@raw.M)@z.T for z in q.reshape(r,b,D)])
    def psd(h):
        d,v=np.linalg.eigh(h)
        return v[:,-c:]*np.sqrt(d[-c:].clip(0))
    z=L.transpose(0,2,1)@w
    t=np.array([psd(f@f.T) for f in z])
    keep=[qr(f,mode='economic',pivoting=True,check_finite=False)[2][:c] for f in z]
    projected=np.empty((r,r,b,c))
    for j in range(r): projected[:,j]=cross[:,j]@t[j]
    for k in range(sweeps+1):
        if k in (0,1,4,sweeps):
            # Undo the arbitrary eigenvector rotation before reintroducing the copy tax.
            out=[]
            for l,x,old,ids in zip(L,t,z,keep):
                rot,_=orthogonal_procrustes(x,old[:,ids])
                out.append(solve_triangular(l.T,x@rot,lower=False))
            wj=np.stack(out)
            log('rank_drop',sweep=k,c=c,e_raw_mHa=score(raw,u,wj,layout(r)[0]))
        if k<sweeps:
            for i in range(r):
                y=projected[i].transpose(1,0,2).reshape(b,r*c)
                t[i]=psd(target[i]+t[i]@t[i].T-y@y.T)
                projected[:,i]=cross[:,i]@t[i]
    return wj

