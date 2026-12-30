# SPDX-License-Identifier: Apache-2.0
"""Discrete projected search with exact simultaneous rechecks in packed coordinates."""
from qat import *
def polish(src,out,bro,iters=24,cycles=3,pen=1.e-8):
    z=np.load(src+'.npz');w=gpu(z['w']); r,b,c=w.shape
    f=np.load('reference.npz')
    V=f['v']; step=np.pi/2**(bro-1)
    Q=Fit(V,w.shape)
    W=gpu(z['words'].reshape(-1,75),t.int32)
    offsets=t.stack((-t.eye(75,device='cuda',dtype=t.int32),t.eye(75,device='cuda',dtype=t.int32)),dim=1).reshape(1,-1,75)
    def decode_q(wd):
        a=wd*step
        co,si=a.cos(),a.sin()
        u=t.ones_like(co[...,:1])
        for m in (1,2,4,8,16,32,64):
            k=min(n-m,m);v=u[...,:k]
            u=t.cat((v*co[...,m-1:m+k-1],u[...,k:],v*si[...,m-1:m+k-1]),dim=-1)
        return u
    def err(z):
        return t.addmm(Q.v,z.T,z,beta=-1.).square().sum()
    def tensor(x):
        return t.index_select(x/Q.fac,-1,Q.ix).reshape(-1,76,76)
    ar=t.arange(r*b,device='cuda')
    low=float('inf')
    for rep in range(cycles):
        for jj in range(iters):
            u=decode_q(W)
            z,X=Q.forward(u.reshape(r,b,n),w)
            cur=t.addmm(Q.v,X.T,X,beta=-1.)
            base=cur.square().sum()
            Y=(w@X.view(r,c,-1)).reshape(r*b,-1)
            gY=Y@cur
            acc=(w*w).sum(-1).reshape(-1,1)
            sY=(Y*Y).sum(-1,True)
            values=[];trials=[]
            chunk=int(os.environ.get("CLIF_ROWS","128"))
            for l in range(0,r*b,chunk):
                sl=slice(l,l+chunk)
                v=decode_q(W[sl,None,:]+offsets)
                plus=v+u[sl,None,:]
                dv=v-u[sl,None,:]
                x2=(dv*dv).sum(-1)
                dsq=2*x2-.5*x2.square()
                dy=((dv@tensor(Y[sl]))*plus).sum(-1)
                df=((dv@tensor(gY[sl]))*plus).sum(-1)
                # The omitted 2*a*dFd term can change the ranking, so
                # every batch is reevaluated against the full residual.
                score=4*df+2*sY[sl]*dsq+2*dy.square()+4*acc[sl]*dy*dsq+(acc[sl]*dsq).square()
                score.masked_fill_(dsq<1.e-13,t.inf)
                a,idx=score.min(-1)
                values.append(a);trials.append(idx)
            val=t.cat(values);ix=t.cat(trials)
            order=val.argsort()
            count=int((val< -1.e-13).sum())
            while count:
                ids=order[:count]
                test=W.clone()
                test[ids]+=offsets[0,ix[ids]]
                e=err(Q.forward(decode_q(test).reshape(r,b,n),w)[1])
                if e<base-1.e-11:W=test;break
                count//=2
            if jj%5==0 or not count:print(out,rep,jj,'before',float(base.sqrt()),'changes',count,flush=True)
            if not count:break
        words=cpu(W).astype(np.int64)%(1<<bro)
        U=decode(words*step,tree()).reshape(r,b,n)
        F=Frozen(V,w.shape,gpu(U),pen)
        w=train(F,w.flatten().clone(),steps=425,hist=8,eps=.00025,report=425).reshape(r,b,c)
        x=buildX(U,cpu(w).astype(float))
        score=np.linalg.norm(x.T@x-V)
        print(out,'FP64 e2',score,flush=True)
        if score<low:
            low=score
            np.savez(out,u=U,w=cpu(w).astype(float),words=words)
    if low<.019995 and not src.startswith("r3b316c139_"):assess(out,bro)
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name())
    for arg in sys.argv[1:]:
        src,out,bro,cycles,k=arg.split(':')
        polish(src,out,int(bro),iters=20,cycles=int(cycles),pen=float(k))



