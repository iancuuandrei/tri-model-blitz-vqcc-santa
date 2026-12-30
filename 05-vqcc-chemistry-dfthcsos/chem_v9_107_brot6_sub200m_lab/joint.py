# SPDX-License-Identifier: Apache-2.0
from measure import *
# Select a rank-one atom against multiple residual fields jointly.
def joint(name,tree='best',bits=6,D=1920,style='pivot',K=400,iters=3,prefix=550):
    e=edges(tree);Z=modes(K)
    Q=np.empty((D,P));U=np.zeros((D,N));events=[]
    axes=76 if style in ('axes','pairs','hybrid') else 0
    score=np.sum(Z*Z,axis=0)
    for i in range(D):
        if i<axes:u=np.eye(N)[i]
        elif style=='pairs' or (style=='hybrid' and i<prefix):
            a=score.argmax();u=np.zeros(N);u[I[a]]=u[J[a]]=1./np.sqrt(2.)
        else:
            a=score.argmax()
            r=Z[:,a]@Z
            for t in range(iters):
                H=unpack(r);d,V=np.linalg.eigh(H);v=V[:,np.argmax(abs(d))]
                if t+1==iters:break
                p=v[I]*v[J]*S
                r=(Z@p)@Z
            w,u,_=solve(e,H,v,bits=bits)
        U[i]=u;p=u[I]*u[J]*S
        q=p-(Q[:i]@p)@Q[:i] if i and i>=axes else p
        n=np.linalg.norm(q)
        if n<1.e-6:raise RuntimeError(('dependent',i,n))
        if n<.1:q-=(Q[:i]@q)@Q[:i]
        q/=np.linalg.norm(q); Q[i]=q
        x=Z@q;score+=q*((x@x)*q-2*(x@Z));rank1(Z,x,q)
        if i+1 in sizes or i==D-1:
            val=float(np.linalg.norm(Z)*1e3)
            log(name,i+1,'truncated one-sided',val)
            events.append([i+1,val])
            np.savez(name+'.npz',tree_edges=e,words2=canon(e,U[:i+1],bits),bits=bits)
            save(name+'.json',dict(method=style,K=K,prefix=prefix,power=iters,tree=tree,bits=bits,log=events,peak_bytes=peak()))
if __name__=='__main__':
    for job in sys.argv[1:]:
        name,tree,style,bits,prefix=job.split(':')
        joint(name,tree,int(bits),1920,style,prefix=int(prefix));measure(name)


