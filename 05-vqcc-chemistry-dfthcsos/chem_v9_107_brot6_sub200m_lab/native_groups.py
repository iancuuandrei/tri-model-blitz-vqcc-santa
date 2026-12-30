# SPDX-License-Identifier: Apache-2.0
from groups import *
# Produce localized square-root modes by greedy Cholesky pivoting on the positive part.
def cholesky(n):
    v=np.load('modes.npy',mmap_mode='r')[:930];l=np.load('evals.npy')[:930]
    Z=v*np.sqrt(l[:,None]);del v
    out=np.empty((n,P));sq=np.einsum('ij,ij->j',Z,Z)
    for i in range(n):
        a=np.argmax(sq);p=Z[:,a].copy();p/=np.linalg.norm(p)
        out[i]=p@Z;sq-=out[i]**2;rank1(Z,p,out[i])
    return out
def allocate(x,r,c):
    # Cover high-amplitude fields first, pairing spatially co-localized fields.
    weights=np.linalg.norm(x,axis=1)
    profiles=np.sum(unpack(x)**2,axis=1)
    profiles/=np.linalg.norm(profiles,axis=1,keepdims=True)
    order=np.argsort(-weights);perm=np.empty((r,c),int)
    perm[:,0]=order[:r];acc=profiles[order[:r]].copy()
    for i in range(1,c):
        avail=np.ones(r,bool)
        for t in order[i*r:(i+1)*r]:
            j=np.argmax(np.where(avail,(acc@profiles[t])/np.linalg.norm(acc,axis=1),-10.))
            perm[j,i]=t;avail[j]=False
            acc[j]+=profiles[t]*weights[t]/weights[perm[j,0]]
    return x[perm]
def groupfit(Z,e,B):
    y=Z.copy();u=np.empty((B,76));F=np.empty((B,P));q=np.empty_like(F)
    for i in range(B):
        a=np.argmax(np.einsum('ij,ij->j',y,y));v=y[:,a]@y
        for t in range(2):
            h=unpack(v);d,X=np.linalg.eigh(h);x=X[:,np.argmax(abs(d))]
            if t==0:v=(y@(x[I]*x[J]*S))@y
        wi,u[i],_=solve(e,h,x)
        F[i]=u[i,I]*u[i,J]*S
        p=F[i]-(q[:i]@F[i])@q[:i]
        p/=np.linalg.norm(p);q[i]=p
        rank1(y,y@p,p)
    for _ in range(5):
        co=np.linalg.solve(F@F.T,F@Z.T)
        y=Z-co.T@F
        words=canon(e,u,6)
        for i in range(B):
            a=co[i];h=unpack((a@y)/(a@a)+F[i])
            v=solve(e,h,w=words[i],ab=0)[1]
            alt=solve(e,h,np.linalg.eigh(h)[1][:,-1],ab=0)[1]
            if alt@h@alt>v@h@v:v=alt
            p=v[I]*v[J]*S
            rank1(y,np.ascontiguousarray(a),p-F[i]);F[i]=p;u[i]=v
    return u
def direct(r,b,c):
    e=edges('best')
    Z=allocate(cholesky(r*c),r,c)
    log(r,b,c,'ready')
    U=np.concatenate([groupfit(z,e,b) for z in Z]);del Z
    name=f'local{r}_{b}_{c}'
    np.savez(name+'.npz',tree_edges=e,words2=canon(e,U,6),bits=6)
    measure(name)
    run(r,b,c,name,sweeps=8,signed=120 if b<=31 else 0)
if __name__=='__main__':
    for job in sys.argv[1:]:direct(*map(int,job.split(':')))

