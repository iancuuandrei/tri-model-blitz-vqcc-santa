# SPDX-License-Identifier: Apache-2.0
"""Discrete coordinate descent with the exact rank-two residual update on Sym(76)."""
import argparse, time
from pathlib import Path
import numpy as np
from chem import N, P, scale, i, j, index, step, decode, pack, exact, problem
from train import T, D, it, arr, cpu, Objective, chart

def test_update(u,w,h,r,b,new):
    a=pack(u); x=w.transpose(0,2,1)@a
    v=x.reshape(-1,P); F=v.T@v-h
    d=pack(new)-a[r,b]; c=w[r,b]
    z=c@x[r]+.5*(c@c)*d
    pred=F+np.outer(d,z)+np.outer(z,d)
    u=u.copy();u[r,b]=new
    v=(w.transpose(0,2,1)@pack(u)).reshape(-1,P)
    return np.max(np.abs(pred-(v.T@v-h)))

class Grid:
    def __init__(self,e,G):
        self.e=e
        self.H=G
        self.I,self.J,self.S,self.index=it(i),it(j),arr(scale),it(index)
        # Each phi[j] is the path to one angle. The unaffected other
        # rotations multiply to a partial product, even at exact zeros.
        paths=chart(e)
        side=np.ones((N-1,N),int)*2
        for leaf,row in enumerate(paths):
            for k in row:
                if k<2*(N-1):side[k%(N-1),leaf]=k//(N-1)
        self.side=it(side);self.paths=it(paths)
        self.angle=T.arange(N-1,device=D)
        self.sign=arr([-1.,1.])
        self.moves=T.arange(N-1,device=D)[None,:,None]
        self.lut=arr(np.array([np.cos(np.arange(128)*step),np.sin(np.arange(128)*step)]).T)
    def packed(self,u):return u[...,self.I]*u[...,self.J]*self.S
    def variants(self,words):
        n=words.shape[0]
        cs=self.lut[words]
        all_cs=T.cat((cs.transpose(1,2).reshape(n,-1),T.ones((n,1),device=D)),1)
        paths=all_cs[:,self.paths]
        u=paths.prod(-1)
        # Product over all factors except this split. Use a zero count
        # so a change can also open a currently absent subtree.
        zero=paths.abs()<1e-10
        nonzero=T.where(zero,1.,paths).prod(-1)
        counts=zero.sum(-1)
        old=T.where(self.side==0,cs[:,:,0,None],cs[:,:,1,None])
        ignore=self.side==2
        newcs=self.lut[(words[:,:,None]+it([-1,1]))%128]
        fresh=T.where(self.side[None,:,None,:]==0,newcs[:,:,:,0,None],newcs[:,:,:,1,None])
        omit=(old.abs()<1.e-10)
        num=nonzero[:,None,:]/T.where(omit,1.,old)
        num=T.where(counts[:,None,:]>omit.long(),0.,num)
        v=T.where(ignore[None,:,None,:],u[:,None,None,:],num[:,:,None,:]*fresh)
        return u,v.reshape(n,-1,N)
    def update(self,integer,w,sweeps,allow=None):
        """One proposal per row. Score every accepted batch including all cross terms."""
        r,b,c=w.shape; n=r*b
        words=it(integer.reshape(n,-1)%128)
        W=arr(w)
        gram=W@W.mT
        a2=gram.diagonal(dim1=-1,dim2=-2).reshape(n,1)
        ids=T.arange(n,device=D)
        allowed=None if allow is None else T.as_tensor(allow,device=D)
        def dot(a,b):return (a*b).sum(-1)
        def evaluate(v,m):return dot(v@m,v)
        for sweep in range(sweeps):
            u,v=self.variants(words)
            p=self.packed(u).reshape(r,b,-1)
            x=W.mT@p; y=x.reshape(-1,P)
            z=(W@x).reshape(n,P)
            F=y.T@y-self.H
            fz=z@F
            dv=v-u[:,None,:]
            def quadratic(a):
                m=(a/self.S)[:,self.index]
                return dot(dv@m,v+u[:,None,:])
            # Fast screening. d^T F d is deferred to exact scoring of the shortlist.
            dz=quadratic(z)
            dv2=dot(dv,dv)
            d2=(2*dv2-.5*dv2.square()).clamp(min=0.)
            change=4*quadratic(fz)+2*(d2*dot(z,z)[:,None]+dz.square())+4*a2*dz*d2+a2.square()*d2.square()
            change[d2<1.e-13]=T.inf
            if allowed is not None:change[:,~allowed.repeat_interleave(2)]=T.inf
            # Re-evaluate the best few angles of each row. Use direct
            # differences of packed projectors for very small subtrees.
            sel=change.topk(2,dim=1,largest=False).indices
            d=self.packed(v[ids[:,None],sel])-p.reshape(n,1,P)
            zd=z[:,None,:]+.5*a2[:,:,None]*d
            fd=d.reshape(-1,P)@F
            dl=4*dot(zd,fd.reshape(n,-1,P))+2*(dot(d,d)*dot(zd,zd)+dot(d,zd).square())
            dl[~change.gather(1,sel).isfinite()]=T.inf
            best,idx=dl.min(1)
            proposal=sel[ids,idx]
            d=d[ids,idx]
            # Multiple simultaneous changes to a block also modify z.
            # Zmid = w X + 1/2 w w^T D folds in their cross terms.
            order=best.argsort()
            count=int((best<-1.e-15).sum())
            if count==0:break
            accepted=0
            while count>0:
                chosen=order[:count]
                dt=T.zeros_like(z)
                dt[chosen]=d[chosen]
                mid=z+.5*(gram@dt.reshape(r,b,P)).reshape(n,P)
                part=dt[chosen].T@mid[chosen]
                delta=part+part.T
                df=float((delta*(2*F+delta)).sum())
                if df<-1.e-15:
                    q=proposal[chosen]
                    words[chosen,q//2]=(words[chosen,q//2]+(2*(q%2)-1))%128
                    accepted=count
                    break
                count//=2
            if sweep%5==0: print('grid',sweep,accepted,float(T.linalg.vector_norm(F))*1000,df,flush=True)
            if accepted==0:break
        return words.cpu().numpy().reshape(integer.shape)

def optimize(infile,out,cycles,sweeps,iters,mask,reg):
    z=np.load(infile)
    e=z['edges'];w=z['w'];t=z['t']
    h=problem()['G'];G=arr(h); grid=Grid(e,G)
    allowed=np.zeros(75,bool)
    for k in mask:allowed[5*k:5*k+5]=True
    integer=np.rint(t/step).astype(int)%128
    start=time.time()
    best=exact(decode(integer*step,e),w,h)
    print('initial',best,flush=True)
    for a in range(cycles):
        new=grid.update(integer,w,sweeps,allowed)
        nn=int(np.sum(new!=integer))
        th=new*step
        obj=Objective(G,th,w,e,np.zeros_like(th,bool),0.,reg)
        _,nw,n,_=obj.fit(iters)
        exact2=exact(decode(th,e),nw,h)
        print('cycle',a,'moves',nn,'e2',exact2,'iterations',n,'sec',time.time()-start,flush=True)
        if exact2>=best:break
        best=exact2; w=nw; integer=new
        np.savez(out,w=w,t=th,edges=e)
        if nn==0:break
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('infile');p.add_argument('out');p.add_argument('--cycles',type=int,default=5)
    p.add_argument('--sweeps',type=int,default=24);p.add_argument('--iters',type=int,default=120)
    p.add_argument('--mask',type=int,nargs='+',default=list(range(15)))
    p.add_argument('--reg',type=float,default=0.)
    optimize(**vars(p.parse_args()))
