# SPDX-License-Identifier: Apache-2.0
"""A1. Explicit signs and replicated tangent coordinates for magnitude classes."""
from device92 import *
from apex import tensor,unit
class Grouped(Engine):
    def group_mean(self,g):
        return (self.pool@g).index_select(0,self.membership)
    def refresh_metric(self,d):
        super().refresh_metric(self.group_mean(d))
def cluster(u,m,w):
    rng=np.random.default_rng(92)
    x=abs(u)
    wt=np.linalg.norm(w.reshape(len(u),-1),axis=1)
    pick=[np.argmax(wt)]
    dist=np.ones(len(x))
    while len(pick)<m:
        dist=np.minimum(dist,1-x@x[pick[-1]])
        dist[pick]=0
        score=dist.clip(0)*wt
        pick.append(rng.choice(len(x),p=score/score.sum()))
    v=x[pick]
    for k in range(60):
        labels=(x@v.T).argmax(1)
        assert np.all(np.bincount(labels,minlength=m)>0)
        new=unit((np.eye(m)[labels].T*wt)@x)
        if np.array_equal(new,v): break
        v=new
    return labels,v,np.where(u>=0,1.,-1.)
def flips(eng,u,w,signs):
    # For projector change d, Delta K = a d' + d a' + q d d'.
    # The sparse single-flip d is supported at (p,j) for j != p.
    uu,ww,y,e=eng.exact(eng.x)
    a=(ww@y.view(11,37,-1)).view(len(u),-1)
    q=ww.square().sum(-1).reshape(-1,1)
    aa=a.square().sum(1,keepdim=True)
    ae=a@e
    ids=eng.sym.long()
    scores=[]
    diag=t.eye(76,device='cuda',dtype=t.float64)
    for begin in range(0,76,8):
        ix=ids[begin:begin+8]
        d=(-2*np.sqrt(2.))*uu[:,begin:begin+8,None]*uu[:,None,:]*(1-diag[begin:begin+8])
        d2=d.square().sum(-1)
        ad=(a[:,ix]*d).sum(-1)
        de=(ae[:,ix]*d).sum(-1)
        ed=e[ix[:,:,None],ix[:,None,:]]
        ded=((d.transpose(0,1)@ed).transpose(0,1)*d).sum(-1)
        scores.append(4*de+2*q*ded+2*aa*d2+2*ad.square()+4*q*ad*d2+q.square()*d2.square())
    cost=cpu(t.cat(scores,1))
    v=cost.min(1)
    ids=np.argsort(v)
    ids=ids[v[ids]<-1.e-15]
    if not len(ids): return 0,None
    old=float(e.square().sum())
    while len(ids):
        cols=cost[ids].argmin(1)
        test=u.copy()
        test[ids,cols]*=-1
        trial=eng.join(gpu(test),ww)
        new=float(eng.exact(trial)[3].square().sum())
        if new<old:
            u[:]=test
            signs[ids,cols]*=-1
            eng.signs.copy_(gpu(signs))
            return len(ids),dict(predicted_sum=v[ids].sum(),actual=new-old)
        ids=ids[:len(ids)//2]
    return 0,None
def run(log,raw,native,m,n):
    z,pin=warm(37)
    orig,w,tie=z['u'],z['w'],z['tie']
    labels,v,signs=cluster(orig,m,w)
    u=signs*v[labels]
    eng=Grouped(raw,tie,z['edges'],37,native,log)
    pool=(np.eye(m)[labels].T/np.bincount(labels)[:,None])
    eng.pool,eng.membership,eng.signs=gpu(pool),gpu(labels,t.long),gpu(signs)
    log('init',stage=True,templates=m,state=pin,cosine=np.quantile((u*orig).sum(1),[0,.5,1]),max_group=np.bincount(labels).max())
    flips_total=0
    def snapshot():
        i=eng.accepted
        y=tensor(u,w,tie)
        ec=1000*np.linalg.norm(y.T@y-raw.M)
        vv=pool@(u*signs)
        assert np.max(abs(vv[labels]*signs-u))<1e-10
        folder=log.path/f's{i:05d}'
        sha=states.save(folder,u=u,w=w,tie=tie,v=np.abs(vv),labels=labels,signs=np.where(u<0,-1,1).astype('i1'))
        log('snapshot',stage=True,step=i,state_sha256=sha,raw_mHa=ec,flips=flips_total)
        return ec
    snapshot()
    while eng.accepted<n:
        count=min(500,n-eng.accepted)
        u,w,k=eng.solve(u,w,count,'A1',gamma=0.,check=eng.accepted==0)
        assert k==count
        nf,details=flips(eng,u,w,signs) if eng.accepted<n else (0,None)
        flips_total+=nf
        log('flip',step=eng.accepted,accepted=nf,delta_sq=details)
        ec=snapshot()
        flush()
    return dict(templates=m,steps=eng.accepted,final_raw_mHa=ec,max_anchor_drift=eng.drift,evals=eng.calls,flips=flips_total)
if __name__=='__main__':
    m,n=map(int,sys.argv[1:3])
    job(f'A1_{m}_{n}',run,m,n)
