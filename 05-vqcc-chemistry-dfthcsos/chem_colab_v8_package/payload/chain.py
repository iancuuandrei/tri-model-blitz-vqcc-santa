# Colab V8 adaptation, Apache-2.0
# Astra 96: use sorted lower bounds in the same exact tag update.
# Modified 2026 by V7-APEX to exploit protected sign orientations.
# SPDX-License-Identifier: Apache-2.0
"""Exact signed-grid trellis on contiguous follower chains.
For all nodes j in a chain use a common full-rank syndrome P. Adjacent checks
are equivalent to P x_j = t_j XOR s, with s unrestricted for each row.
Price each five-word node by DP and eliminate s by an exact min over 2**k.
"""
import numpy as np
import ctypes as ct
from pathlib import Path
from codes import solve, masks, separated, parity, signed
from orientation import frame, shift, canonical, planted_shift, controls, SEED, colors
from resources import rank
from scipy.optimize import linear_sum_assignment
dll=ct.CDLL(str(Path(__file__).with_name(('tags96.dll' if __import__('os').name=='nt' else 'tags96.so'))))
for func,ints in [(dll.assign_chains,5),(dll.tag_costs,6)]:
    func.restype=None
    func.argtypes=[ct.c_int]*ints+[ct.c_void_p]*(9-ints)

def ranges(followers,style=0):
    # The first batches, typically containing the stiffest rotations, stay free.
    count=max(1,min(15-followers,followers, 
        (max(1,12-followers) if style==0 else (1 if style==1 else 15-followers))))
    assert 1<=followers<=14
    nodes=followers+count
    pieces=np.array_split(np.arange(15-nodes,15),count)
    return [(int(a[0]),int(a[-1])+1) for a in pieces]

def basis(seed,k):
    rng=np.random.default_rng(seed)
    P=[]
    for i in range(5):
        row=[]
        if k==6:
            # Distinct cheapest one-step syndromes and independent columns.
            row=[1<<i]
        while len(row)<6:
            trial=int(rng.integers(1,1<<k))
            if rank(row+[trial])>len(row):row.append(trial)
        P.append(row)
    if rank(sum(P,[]))!=k:return basis(seed+77,k)
    return np.array(P,'u2')

def make_book(followers,seed,k=6,style=0):
    chains=[]
    for start,stop in ranges(followers,style):
        if k==6 and seed%3==0:P=separated(seed+start)[:5]
        elif k==6 and seed%3==1:P=masks(k,seed+start)[:5]
        else:P=basis(seed+start,k)
        assert rank(list(map(int,P.flat)))==k
        chains.append(dict(start=start,stop=stop,P=P.tolist(),k=k))
    return chains

def envelope(chains):
    head=chains[0]['start'];m=15-head;k=chains[0]['k']
    assert 1<=k<=14 and all(c['k']==k for c in chains)
    assert [j for c in chains for j in range(c['start'],c['stop'])]==list(range(head,15))
    return head,m,k

def plans_of(chains,T):
    head,m,k=envelope(chains)
    plans=[]
    for ch in chains:
        for j in range(ch['start']+1,ch['stop']):
            labels=T[:,j-head]^T[:,j-head-1]
            plans.append(dict(idx=list(range(5*j-5,5*j+5)),P=ch['P']*2,batch=j,k=k,
                        labels=labels.tolist(),G=labels[::16].tolist(),L=(labels[:16]^labels[0]).tolist()))
    return plans

def check(w,plans,start=0):
    for p in plans:
        tags=np.array(p['labels'][start:start+len(w)],'u2')
        assert np.array_equal(parity(w[:,p['idx']],np.asarray(p['P'])),tags),p['batch']
        a=start+np.arange(len(w))
        assert np.array_equal(tags,np.array(p['G'])[a//16]^np.array(p['L'])[a%16])

def project(x,g,h,chains,T,floor=-1.,split=False):
    """x is signed-canonical storage after removing the known pi offsets."""
    head,m,k=envelope(chains)
    assert k<=10 or (k<=12 and all(a["stop"]==a["start"]+2 for a in chains)); n=len(x);S=1<<k
    assert x.shape==(n,75) and g.shape==x.shape==h.shape and T.shape==(n,m)
    assert np.all(x>>6==((x>>5)&1))
    out=x.copy()
    groups=[]
    val=np.zeros(n)
    for ch in chains:
        lo,hi=ch['start'],ch['stop']
        P=np.asarray(ch['P'],'u2')
        if k>=9 and hi==lo+2 and not split:
            ids=list(range(5*lo,5*hi))
            target=T[:,lo-head]^T[:,lo-head+1]
            cand,price=solve(x[:,ids],g[:,ids],h[:,ids],np.vstack([P,P]),k,goals=target,radius=63,floor=floor)
            out[:,ids]=cand
            groups.append(ids)
            val+=price
            continue
        cost=np.zeros((n,S),float)
        for j in range(lo,hi):
            a=slice(5*j,5*j+5)
            curr=solve(x[:,a],g[:,a],h[:,a],P,k,radius=63,floor=floor)
            cost+=curr[np.arange(n)[:,None],T[:,j-head,None]^np.arange(S)]
        best=cost.argmin(1)
        if split:
            base=parity(x[:,5*lo:5*lo+5],P)^T[:,lo-head]
            best=base
        val+=cost[np.arange(n),best]
        for j in range(lo,hi):
            a=slice(5*j,5*j+5)
            out[:,a],_=solve(x[:,a],g[:,a],h[:,a],P,k,best^T[:,j-head],63,floor)
            if split:groups.append(list(range(5*j,5*j+5)))
        if not split:groups.append(list(range(5*lo,5*hi)))
    return out,groups,val

def grouped(x,g,h,chains,T,safety=1.,split=False):
    out,groups,_=project(x,g,safety*h,chains,T,split=split)
    head=5*chains[0]['start']
    if head:
        r=signed(x[:,:head])
        d=np.rint(-g[:,:head]/np.maximum(2*safety*h[:,:head],1.e-23)).clip(-2,2)
        out[:,:head]=((r+d).clip(-32,31)%128).astype('u1')
        groups.extend([[j] for j in range(head)])
    move=signed(out)-signed(x)
    change=-move*(g+move*h)
    return out,np.stack([change[:,a].sum(1) for a in groups],axis=1),groups

def price_blocks(q,g,h,tree,chains,b,seed=SEED,weight1=.45):
    # No giant table of row pairs. Within each physical group we need at
    # most 17 distinct gauges. Price exactly those orientations.
    head,m,k=envelope(chains)
    assert k<=10
    c=colors(len(q),seed)[np.arange(len(q))//8]
    from orientation import sign_certificate
    if sign_certificate(tree).all(): c=np.zeros_like(c)
    blocks=[]
    for i in [0,*range(76,len(q),b)]:
        n=b if i else 76
        sl=slice(i,i+n)
        vals,ids=np.unique(c[sl],return_inverse=True)
        a=np.empty((len(vals),n,m,1<<k),'f4')
        for p,col in enumerate(vals):
            off=shift([col])
            rew,d,_=frame(q[sl],tree,off)
            x=rew^off
            grad=g[sl]*d
            for ch in chains:
                P=np.asarray(ch['P'],'u2')
                for j in range(ch['start'],ch['stop']):
                    span=slice(5*j,5*j+5)
                    a[p,:,j-head,:]=solve(x[:,span],grad[:,span],h[sl,span],P,k,radius=63,floor=.02)
        if i==0:a*=weight1
        blocks.append((i,n,np.ascontiguousarray(ids,'i4'),a))
    return blocks

def assignment(blocks,T,chains):
    head,m,k=envelope(chains)
    assert k<=10
    order=np.arange(len(T));value=0.
    picked=np.empty((len(T),m,1<<k),'f4')
    assert T.flags.c_contiguous and T.dtype==np.uint16
    for i,n,ids,C in blocks:
        bill=np.zeros((n,n),'f8')
        for ch in chains:
            dll.assign_chains(n,m,1<<k,ch['start']-head,ch['stop']-head,
                         C.ctypes.data,ids.ctypes.data,T[i:].ctypes.data,bill.ctypes.data)
        take=linear_sum_assignment(bill.T)[1]
        value+=bill[take,np.arange(n)].sum()
        order[i:i+n]=i+take
        picked[i:i+n]=C[ids,take]
    return value,order,picked

def optimize_labels(price,T,chains,rng,cycles=2):
    # Exact coordinate descent in every bank and every low label, jointly
    # minimizing all row anchor syndromes on each single-node update.
    head,m,k=envelope(chains)
    S=1<<k;n=len(price)
    row=np.arange(n);ar=np.arange(S)
    Gs=(n+15)//16
    mat=np.zeros((Gs*16,S),'f8')
    assert price.dtype==np.float32 and price.flags.c_contiguous
    for ch in chains:
        l=ch['start']-head;r=ch['stop']-head
        for j in rng.permutation(np.arange(l,r)):
            dll.tag_costs(n,m,S,l,r,int(j),price.ctypes.data,T.ctypes.data,mat.ctypes.data)
            costs=mat.reshape(Gs,16,S)
            low=T[:16,j]^T[0,j]
            high=T[::16,j].copy()
            for a in range(cycles):
                if a<cycles-1:
                    bylow=sum(costs[i][:,ar^f] for i,f in enumerate(high))
                    low=bylow.argmin(1)
                    low^=low[0].copy()
                byhigh=sum(costs[:,i,ar^f] for i,f in enumerate(low))
                high=byhigh.argmin(1)
            T[:,j]=low[row%16]^high[row//16]
    for ch in chains:
        l=ch['start']-head;r=ch['stop']-head
        T[:,l:r]^=T[:,l:l+1].copy()
    assert not np.any(T^T[row%16]^T[row//16*16]^T[0])

def design(q,g,h,tree,w,chains,seed,rounds=5,tries=2,weight1=.45,log=None):
    rng=np.random.default_rng(seed)
    b=w.shape[1];head,m,k=envelope(chains)
    n=len(q);S=1<<k
    blocks=price_blocks(q,g,h,tree,chains,b,weight1=weight1)
    if log:log("price_blocks",MB=sum(a.nbytes for _,_,_,a in blocks)/1e6)
    best=None
    for trial in range(tries):
        high=rng.integers(S,size=((n+15)//16,m),dtype='u2')
        low=rng.integers(S,size=(16,m),dtype='u2')
        T=np.ascontiguousarray(high[np.arange(n)//16]^low[np.arange(n)%16])
        trace=[]
        for it in range(rounds+1):
            v,order,picked=assignment(blocks,T,chains)
            trace.append(v)
            if len(trace)>1:assert trace[-1]<=trace[-2]+1e-12,(trace,trial)
            if it==rounds:break
            optimize_labels(picked,T,chains,rng)
        if log:log("matching",trial=trial,trace=trace)
        if best is None or v<best[0]:best=v,order,T,trace
    v,order,T,trace=best
    del blocks,picked
    off=planted_shift(n)
    rew,d,s=frame(q[order],tree,off)
    x=rew^off
    out,_,prices=project(x,g[order]*d,h[order],chains,T,floor=.02)
    assert np.isclose(v,prices[:76].sum()*weight1+prices[76:].sum(),rtol=3e-6,atol=1.e-15)
    plans=plans_of(chains,T)
    check(out,plans)
    ww=w.reshape(-1,w.shape[-1])[order[76:]-76].reshape(w.shape)
    meta=dict(plans=plans,chains=chains,labels=T.tolist(),gauge=controls(n),gauge_seed=SEED,
              order=order.tolist(),bank_size=16,frame='post_sign',trace=trace,seed=seed)
    return out,ww,meta




