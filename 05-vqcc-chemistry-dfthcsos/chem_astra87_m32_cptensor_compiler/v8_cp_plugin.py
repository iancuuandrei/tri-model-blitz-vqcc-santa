# SPDX-License-Identifier: Apache-2.0
"""V8-OMEGA hard projection and differentiable fixed-XOR loss.

The hard fit is on the CPU. The minibatch path stays on the tensor's existing
device. Importing the plugin changes no environment, no working directory and
no device state. Angles are in bins, i.e. radians * 64/pi.
"""
import numpy as np

def gauge_check(q,tree,reconstruct):
    """Use the SAME rows and edges for both exact charts. No weight change."""
    from cp_solver import gauge,replant,parity
    q=np.asarray(q)
    if q.ndim!=2 or q.shape[1]!=75 or q.dtype.kind not in 'iu' or np.any(q<0) or np.any(q>127):
        raise ValueError('integer physical angle words required')
    source=reconstruct(q/64,tree)
    norm={}
    tables={}
    for m in (16,32):
        g=gauge(len(q),m)
        tables[m]=z=replant(q,tree,g)
        v=reconstruct(z/64,tree)
        diff=float(np.max(np.abs(v-source*np.sign(np.sum(v*source,axis=1,keepdims=True)))))
        if diff>1e-12 or not np.array_equal(parity(z),g[:,np.arange(75)%5]):
            raise ValueError('non-equivalent sign chart')
        norm[m]=diff
    for m in (16,32):
        if not np.array_equal(replant(tables[48-m],tree,gauge(len(q),m)),tables[m]):
            raise ValueError('chart path dependence')
    return tables,norm

def decode_plan(plan,A):
    """Evaluate the M32 CP polynomial independently of the optimizer."""
    from cp_solver import shear_index
    if plan['kind']!='cp':raise ValueError('expected a CP plan')
    h=np.arange(A)//32
    l=shear_index(A,plan['gates']).astype('i8')
    out=np.asarray(plan['hi'],'u1')[h]^np.asarray(plan['lo'],'u1')[l]
    for f,g,c in zip(plan['u'],plan['v'],plan['w'],strict=True):
        active=(((int(f)>>h)&1)&((int(g)>>l)&1)).astype(bool)
        out[active]^=np.asarray(c,'u1')
    return out

def _conditional(theta,H,d,k,s,chunk=32):
    """Minimum squared loss for each replacement of one transition.

    Left and right partial paths anchor at positions k and k+1. The
    min-plus XOR convolution eliminates the two free anchors exactly.
    """
    A,T,J=theta.shape
    out=np.empty((A,J,s),'f4')
    bins=np.arange(s,dtype='i2')
    xor=bins[:,None]^bins
    for start in range(0,A,chunk):
        sl=slice(start,min(A,start+chunk))
        b=len(theta[sl])
        sides=[]
        for origin,steps in ((k,range(k,-1,-1)),(k+1,range(k+1,T))):
            state=np.zeros((b,J),dtype='i2')
            total=np.zeros((b,J,s))
            for i in steps:
                if i<origin:state^=d[sl,i]
                if i>origin:state^=d[sl,i-1]
                raw=state[:,:,None]^bins
                if s==64:raw=(raw+32)%64-32
                diff=raw-theta[sl,i,:,None]
                if s==128:diff=(diff+64)%128-64
                total+=H[sl,i,:,None]*diff**2
            sides.append(total)
        left,right=sides
        best=np.full_like(left,np.inf)
        for t in range(s):
            np.minimum(best,left[:,:,t,None]+right[:,:,xor[t]],out=best)
        out[sl]=best
    return out

def fit_suffix(q,H,*,locks=1,ccx=183,method='full30',passes=1,target=None):
    """Project post-chart words. Caller owns the existing chart, permutation and W.
    Return physical words, CP plans, fixed deltas and accepted conditional moves.
    """
    from cp_solver import project,fit_cp,parity,signed
    if method not in ('full30','full35','L6','L8','L12'):raise ValueError('CP chart')
    q=np.asarray(q)
    H=np.asarray(H,dtype=float)
    if len(q) not in (1473,1346,1219) or q.shape!=(len(q),75) or q.dtype.kind not in 'iu' or q.min()<0 or q.max()>127 or H.shape!=q.shape or not np.isfinite(H).all() or H.min()<0:
        raise ValueError('expected [A,75] post-chart physical words and nonnegative H')
    if not 1<=locks<=14:raise ValueError('locks')
    q=q.astype('u1')
    head=70-5*locks
    y,plans,initial=project(q,H,locks,method,ccx)
    x=q[:,head:].reshape(len(q),locks+1,5)
    h=H[:,head:].reshape(x.shape)
    s=plans[0]['s']
    theta=(signed(x) if s==64 else x.astype(float)).astype(float) if target is None else np.asarray(target,dtype=float)
    if theta.shape!=x.shape or not np.isfinite(theta).all():raise ValueError('suffix target')
    d=np.stack([decode_plan(p,len(q)) for p in plans],axis=1)
    actual=y[:,head:].reshape(x.shape)
    assert np.array_equal((actual[:,1:]^actual[:,:-1])&(s-1),d)
    trace=[]
    for cycle in range(passes):
        for k in (range(locks) if not cycle%2 else reversed(range(locks))):
            p=_conditional(theta,h,d,k,s)
            old=plans[k]
            z,new=fit_cp(p,ccx,old['L'],gates=old['gates'],rounds=2)
            def value(r):return float(np.take_along_axis(p,r[:,:,None],axis=-1).sum(dtype='f8'))
            before=value(d[:,k]);after=value(z)
            if after<before:
                d[:,k]=z;plans[k]=new
            trace.append(dict(step=cycle,k=15-locks+k,before=before,trial=after,accepted=after<before))
    chosen,loss=nearest_numpy(theta,h,d,s=s)
    chosen=chosen.astype(int)&(s-1)
    if s==64:chosen|=((chosen>>5)^parity(x))<<6
    y[:,head:]=chosen.reshape(len(q),-1)
    assert np.array_equal((chosen[:,1:]^chosen[:,:-1])&(s-1),d)
    return dict(words=y,plans=plans,delta=d,initial_proxy=initial,proxy=loss,trace=trace,s=s)

def _check_shapes(theta,H,delta,s):
    if s not in (64,128) or theta.ndim!=3 or H.shape!=theta.shape or delta.shape!=(theta.shape[0],theta.shape[1]-1,theta.shape[2]):
        raise ValueError('theta, H must be [rows,K+1,lanes] and delta [rows,K,lanes]')
def nearest_numpy(theta,H,delta,*,s=64):
    """Exact common-word projection with a deterministic smallest-code tie break."""
    theta=np.asarray(theta,dtype=float);H=np.asarray(H,dtype=float)
    delta=np.asarray(delta)
    _check_shapes(theta,H,delta,s)
    if delta.dtype.kind not in 'iu' or np.any(delta<0) or np.any(delta>=s) or not np.isfinite(theta).all() or not np.isfinite(H).all() or (H<0).any():
        raise ValueError('bad values')
    codes=np.arange(s,dtype='i2')
    cumulative=np.zeros_like(theta,dtype='i2')
    cumulative[:,1:]=np.bitwise_xor.accumulate(delta,axis=1)
    cost=np.zeros((len(theta),theta.shape[2],s))
    for k in range(theta.shape[1]):
        raw=cumulative[:,k,:,None]^codes
        if s==64:raw=(raw+32)%64-32
        diff=raw-theta[:,k,:,None]
        if s==128:diff=(diff+64)%128-64
        cost+=H[:,k,:,None]*diff**2
    best=cost.argmin(-1)
    y=cumulative^best[:,None,:]
    if s==64:y=(y+32)%64-32
    return y,float(cost.min(-1).sum())

def train_step(theta,H,delta,*,s=64):
    """Device-local PyTorch hard forward with STE and exact envelope penalty.

    theta and H are real tensors in chart bins. Supply long or uint8 delta on
    that device. The penalty uses frozen weights. Validate the plan on CPU first.
    """
    import torch
    _check_shapes(theta,H,delta,s)
    if delta.device!=theta.device or H.device!=theta.device or not theta.is_floating_point() or not H.is_floating_point() or delta.is_floating_point():
        raise ValueError('dtype or device')
    with torch.no_grad():
        codes=torch.arange(s,dtype=torch.long,device=theta.device)
        accum=torch.zeros_like(theta[:,0],dtype=torch.long)
        dtype=torch.float64 if theta.dtype==torch.float64 else torch.float32
        cost=torch.zeros((*accum.shape,s),device=theta.device,dtype=dtype)
        path=[]
        for i in range(theta.shape[1]):
            if i:accum=accum^delta[:,i-1].long()
            path.append(accum)
            raw=accum.unsqueeze(-1)^codes
            if s==64:raw=(raw+32)%64-32
            diff=raw.to(dtype)-theta[:,i].to(dtype).unsqueeze(-1)
            if s==128:diff=(diff+64)%128-64
            cost.addcmul_(diff.square(),H[:,i].to(dtype).unsqueeze(-1))
        bins=torch.stack(path,dim=1)^cost.argmin(-1).unsqueeze(1)
        if s==64:bins=(bins+32)%64-32
        hard=bins.to(theta.dtype)
    diff=theta.to(dtype)-hard.to(dtype)
    if s==128:diff=(diff+64)%128-64
    penalty=(H.detach().to(dtype)*diff.square()).sum()
    return hard+(theta-theta.detach()),penalty

def compile_suffix(q,plans):
    from m32_cp_compiler import packed,compile_cp,prove
    batches=np.asarray(q).reshape(len(q),15,5)
    proofs=[]
    for k,p in enumerate(plans,15-len(plans)):
        prev=list(map(packed,batches[:,k-1]));post=list(map(packed,batches[:,k]))
        ops=compile_cp(prev,post,p)
        proofs.append(dict(k=k,**prove(ops,prev,post)))
    return proofs

def rematch(q,tree,W,H,delta,*,M=32):
    """Exact assignment on one-body and per-rho permutations for fixed deltas.

    For disjoint terminal rotations, chart changes cancel from six-bit targets.
    This routine checks that condition before solving for the new row order.
    """
    from scipy.optimize import linear_sum_assignment
    from cp_solver import replant,gauge,parity,signed,common
    A=len(q)
    d=np.asarray(delta)
    n=d.shape[1];t=n+1
    head=75-5*t
    if not (1<=n<=14 and d.shape==(A,n,5) and d.dtype.kind in 'iu' and d.min()>=0 and d.max()<64 and W.shape[:2]==((A-76)//127,127) and A in (1473,1346,1219) and H.shape==q.shape==(A,75)):
        raise ValueError('suffix, W or delta')
    if len(set(np.asarray(tree[head:]).ravel()))!=10*t:raise ValueError('requires disjoint terminal edges')
    g=gauge(A,M)
    if not np.all(parity(q)==g[:,np.arange(75)%5]):raise ValueError('chart')
    h=H[:,head:].reshape(A,t,5)
    x=q[:,head:].reshape(A,t,5)&63
    take=np.arange(A)
    bounds=[0]+[76+127*i for i in range(1+(A-76)//127)]
    arr=np.zeros(5,'u1')
    start=0.;end=0.
    for a,b in zip(bounds,bounds[1:]):
        size=b-a
        cost=np.empty((size,size))
        for start_at in range(0,size,12):
            i=np.arange(start_at,min(size,start_at+12))
            sx=np.repeat(np.arange(a,b),len(i))
            tx=np.tile(i+a,size)
            xx=x[sx];hh=h[sx]
            word=common(xx,hh,d[tx].transpose(1,0,2),64,arr)
            est=np.sum(hh*(signed(word)-signed(xx))**2,axis=(1,2))
            cost[:,i]=est.reshape(size,-1)
        ix,jx=linear_sum_assignment(cost)
        take[jx+a]=ix+a
        start+=np.trace(cost);end+=cost[ix,jx].sum()
    newq=replant(q[take],tree,g)
    assert np.array_equal(newq[:,head:]&63,q[take,head:]&63)
    word=common(x[take],h[take],d.transpose(1,0,2),64,arr)
    word|=((word>>5)^g[:,None,:])<<6
    newy=newq.copy()
    newy[:,head:]=word.reshape(A,-1)
    w=W.reshape(-1,W.shape[-1])[take[76:]-76].reshape(W.shape)
    return dict(order=take,source=newq,words=newy,W=w,H=H[take],before=float(start),after=float(end))



