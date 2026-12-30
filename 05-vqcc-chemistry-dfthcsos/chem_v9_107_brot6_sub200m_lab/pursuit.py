# SPDX-License-Identifier: Apache-2.0
from masked import *
def pursuit(name,base,cut,D=1920,iters=3,K=400):
    e,w,bits,U=get(base);U=U[:D].copy()
    keep,B=mask(U,cut);X,Y,S0=I[keep],J[keep],S[keep]
    Z=np.ascontiguousarray(modes(K)[:,keep])
    Q=np.empty((D-cut,keep.sum()));score=(Z*Z).sum(0);history=[]
    for i in range(len(Q)):
        a=score.argmax()
        r=Z[:,a]@Z
        for t in range(iters):
            H=np.zeros((N,N));H[X,Y]=H[Y,X]=r/S0
            if t==0:
                d,V=np.linalg.eigh(H);v=V[:,np.argmax(abs(d))]
                wi=solve(e,H,v,bits=bits,sweeps=0)[0]
            else:wi=canon(e,v[None],bits)[0]
            v=optimize(e,H,B,wi,bits,4)
            p=(v[X]*v[Y])*S0
            if t+1!=iters:r=(Z@p)@Z
        q=p-(Q[:i]@p)@Q[:i] if i else p
        nn=np.linalg.norm(q)
        if nn<1.e-6:raise RuntimeError(('dependent',i,nn))
        if nn<.05:q-=(Q[:i]@q)@Q[:i]
        q/=np.linalg.norm(q); Q[i]=q; U[i+cut]=v
        x=Z@q;score+=q*((x@x)*q-2*(x@Z));rank1(Z,x,q)
        if i+1+cut in sizes or i==len(Q)-1:
            val=float(np.linalg.norm(Z)*1e3)
            log(name,i+cut+1,'truncated one-sided',val)
            history.append([i+cut+1,val])
    np.savez(name+'.npz',tree_edges=e,words2=canon(e,U,bits),bits=bits)
    save(name+'.json',dict(method='masked_pursuit',K=K,cut=cut,base=base,iters=iters,log=history,peak_bytes=peak()))
if __name__=='__main__':
    for job in sys.argv[1:]:
        src,cut=job.split(':');name='pm'+cut
        pursuit(name,src,int(cut));measure(name);train(name,'t'+name,1920,int(cut),16,1.55)

