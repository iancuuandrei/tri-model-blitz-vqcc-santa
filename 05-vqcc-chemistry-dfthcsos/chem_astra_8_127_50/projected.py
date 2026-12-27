# SPDX-License-Identifier: Apache-2.0
"""Compensated discrete moves: exactly cancel the part inside the current projector span."""
import numpy as np
from train import T,arr,D,cpu,it,step,N,P,Objective,exact,decode,problem
from rank2 import Grid
import time,sys

def projected(zfile,out,ncycle=6,sweeps=14):
    ref=problem()['G'];G=arr(ref); start=time.time()
    data=np.load(zfile);e=data['edges'];w=data['w']; t=data['t']
    r,b,c=w.shape; n=r*b
    grid=Grid(e,G)
    first=exact(decode(t,e),w,ref)
    print('start',first,flush=True)
    words=it(np.rint(t/step).astype(int).reshape(n,-1)%128)
    eye=T.eye(b,device=D)
    for k in range(ncycle):
        W=arr(w)
        savewords=words.clone()
        moves=0
        for j in range(sweeps):
            u,v=grid.variants(words)
            v=v.reshape(r,b,-1,N)
            u=u.reshape(r,b,N)
            p=grid.packed(u); x=W.mT@p; y=x.reshape(-1,P)
            f=y.T@y-G; cost=(f*f).sum()
            gram=p@p.mT
            inv=T.linalg.inv(gram+2.e-6*eye)
            z=W@x
            fz=(z.reshape(-1,P)@f).reshape(r,b,P)
            def dot(a,b):return (a*b).sum(-1)
            dv=v-u[:,:,None,:]
            def quadratic(a):
                m=(a/grid.S)[:,:,grid.index]
                return dot(dv@m,v+u[:,:,None,:])
            # c = P d. The compensated perturbation to X is w_i d_perp
            # divided by (1 + [Gram^-1 c]_i). Compute all ± one-step trials.
            cross=(dv.reshape(r,-1,N)@u.mT)*((v+u[:,:,None,:]).reshape(r,-1,N)@u.mT)
            proj=(cross@inv).reshape(r,b,-1,b)
            den=1.+proj.diagonal(dim1=1,dim2=3).transpose(1,2)
            norm2=dot(dv,dv)
            d2=((2.*norm2-.5*norm2.square())-dot(proj,cross.reshape_as(proj))).clamp(min=0)/den.square()
            def corrected(mat):
                return (quadratic(mat)-dot(proj,(mat@p.mT)[:,:,None,:]))/den
            dz=corrected(z);dfz=corrected(fz)
            a2=dot(W,W)[:,:,None]
            change=4*dfz+2*d2*dot(z,z)[:,:,None]+2*dz.square()+4*a2*dz*d2+a2.square()*d2.square()
            change[(den.abs()<.08)|(norm2<1.e-13)]=T.inf
            best,idx=change.min(2);order=best.ravel().argsort()
            count=int((best<-4.e-14).sum())
            # Retest the simultaneous change using X'=W'^T(P+D). This includes
            # every quadratic interaction, the d^T F d term, and ridge error.
            before=float(cost)
            while count>0:
                q=order[:count]; rows=q//b; pos=q%b; jj=idx[rows,pos]
                a=T.zeros_like(inv)
                a[rows,pos]=proj[rows,pos,jj]
                wt=T.linalg.solve(eye+a.mT,W)
                pp=p.clone()
                pp[rows,pos]=grid.packed(v[rows,pos,jj])
                yt=(wt.mT@pp).reshape(-1,P)
                ft=yt.T@yt-G
                if float((ft*ft).sum())<before-2.e-11:
                    W=wt
                    words[q,jj//2]=(words[q,jj//2]+(2*(jj%2)-1))%128
                    moves+=count;break
                count//=2
            if count==0:break
        t=words.cpu().numpy().reshape(r,b,-1)*step
        obj=Objective(G,t,cpu(W),e,np.zeros_like(t,bool),0.,0.)
        _,nw,iters,_=obj.fit(140)
        score=exact(decode(t,e),nw,ref)
        print(k,moves,'e2',score,'seconds',time.time()-start,flush=True)
        if score>=first: break
        w=nw;first=score
        np.savez(out,w=w,t=t,edges=e)
        if moves==0:break

if __name__=='__main__':projected(*sys.argv[1:])
