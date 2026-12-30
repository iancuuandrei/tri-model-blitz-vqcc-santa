# SPDX-License-Identifier: Apache-2.0
"""Build a physical-grid proposal from our own independently evaluated cold base."""
import os,sys,json
import numpy as np
from physics import Raw,HERE,STEP,digest,savejson,decode,unpack,summary
from transition import derivatives
from grouped import prices1,y_of
from endgame import LogCPU,STEMS
from orientation import planted_shift,canonical,frame,plant,pure,G16,controls,SEED,sign_certificate
from topology import order_tree
import states,chain
from structured import six_fit,check_six,quad_fit,check_quad,VAL
from v7_tools80 import modes
from codes import separated
from resources import rank
from cotrain import save_grid,refine

def subcode(k,indices,seed):
    # Disjoint direct sums avoid the 2**14 trellis. All five-word nodes on the same
    # chain share the same full-rank binary parity map. Unselected lanes are free.
    a=separated(seed)[:5] if k==6 else (chain.basis(seed,k) if k>6 else np.random.default_rng(seed).integers(1,1<<k,(5,6),dtype="u2"))
    a[[i for i in range(5) if i not in indices]]=0
    if rank(list(map(int,a.flat)))!=k:return subcode(k,indices,seed+7)
    return a
def direct_sum(q,g,h,tree,w,nf,k,seed,steps=4,tries=1):
    head=14-nf;nodes=15-head;n=len(q)
    rng=np.random.default_rng(seed)
    bits=(k//2,k-k//2)
    if k==14:bits=(6,8)
    j=rng.permutation(5);lanes=[j[:2],j[2:]]
    chains=[[dict(start=head,stop=15,k=v,P=subcode(v,ix,seed+t).tolist())] for t,(ix,v) in enumerate(zip(lanes,bits))]
    blocks=[chain.price_blocks(q,g,h,tree,c,127) for c in chains]
    from scipy.optimize import linear_sum_assignment
    best=None
    for _ in range(tries):
        tags=[]
        for v in bits:
            high=rng.integers(1<<v,size=((n+15)//16,nodes),dtype='u2')
            low=rng.integers(1<<v,size=(16,nodes),dtype='u2')
            tags.append(np.ascontiguousarray(high[np.arange(n)//16]^low[np.arange(n)%16]))
        trace=[]
        for it in range(steps+1):
            order=np.arange(n);cost=0.
            chosen=[np.empty((n,nodes,1<<v),'f4') for v in bits]
            for group in zip(*blocks):
                start,size=group[0][:2];bill=np.zeros((size,size))
                for (i,b,ids,costs),v,T in zip(group,bits,tags):
                    chain.dll.assign_chains(b,nodes,1<<v,0,nodes,costs.ctypes.data,ids.ctypes.data,T[i:].ctypes.data,bill.ctypes.data)
                take=linear_sum_assignment(bill.T)[1]
                order[start:start+size]=take+start
                cost+=bill[take,np.arange(size)].sum()
                for (i,b,ids,costs),out in zip(group,chosen):
                    out[i:i+b]=costs[ids,take]
            if trace:assert cost<=trace[-1]+1.e-10
            trace.append(cost)
            if it<steps:
                for price,T,ch in zip(chosen,tags,chains):chain.optimize_labels(price,T,ch,rng)
        if best is None or cost<best[0]:best=cost,order,tags,trace
    _,order,tags,trace=best
    off=planted_shift(n);rew,d,s=frame(q[order],tree,off);x=rew^off
    parts=[]
    for ch,T,ix in zip(chains,tags,lanes):
        y,_,_=chain.project(rew^off,g[order]*d,h[order],ch,T,floor=.02)
        x[:,np.flatnonzero(np.isin(np.arange(75)%5,ix)&(np.arange(75)>=head*5))]=y[:,np.flatnonzero(np.isin(np.arange(75)%5,ix)&(np.arange(75)>=head*5))]
        parts.append(dict(chains=ch,labels=T.tolist(),lanes=ix.tolist()))
    combine=lambda a,b:a^(b<<bits[0])
    P=combine(*[np.asarray(c[0]['P'],'u2') for c in chains])
    joint=[dict(start=head,stop=15,P=P.tolist(),k=k)]
    T=combine(*tags)
    plans=chain.plans_of(joint,T);chain.check(x,plans)
    ww=w.reshape(-1,w.shape[-1])[order[76:]-76].reshape(w.shape)
    return x,ww,dict(order=order.tolist(),plans=plans,labels=T.tolist(),chains=joint,parts=parts,trace=trace)

def soft_order(h,head):
    # Distribute low stiffness rows across disjoint quads. Put the stiffest in
    # the unconstrained slots, honoring one-body and every 127-row boundary.
    n=len(h);a=np.arange(n);order=a.copy()
    for start in [0,*range(76,n,127)]:
        s=slice(start,start+(76 if start==0 else 127));ids=a[s]
        scores=np.sqrt(np.maximum(h[s,5*head:],0)).sum(1)
        low=ids%16
        slot=np.where((low%8)<6,(low//8)*2+(low%2),4)
        order[ids[np.argsort(slot,kind='stable')]]=ids[np.argsort(scores)]
    return order
def run(raw,name,spec):
    # label/followers/m/L/seed/order_mode/iterations/restarts/greedy
    label,*params=spec.split('/')
    nf,m,L,seed,orient,steps,restarts,greedy=map(int,params)
    k=30-m;path=HERE/('submission_'+STEMS[name]+'.npz')
    receipt=json.loads(path.with_suffix('.official.json').read_text())
    assert receipt['gate'] and receipt['archive_sha256']==digest(path)
    log=LogCPU(HERE/'runs'/name/label)
    z=dict(np.load(path,allow_pickle=False));w=z['W'];o=z['H2_I']-w.sum(1)
    edges=z['tree_edges'];q=z['angle_words'];n=len(q)
    u=decode(q[76:],edges)
    assert np.all(q>>6==(q>>5)&1)
    if orient==8:
        from topology import terminal_pairs
        order,stats=terminal_pairs(u,w,edges,q[:76],raw.base-unpack(o.ravel()@y_of(u,w)))
    elif orient:
        groups=[dict(start=14-nf,stop=15)] if k>10 and orient!=9 else chain.make_book(nf,seed,k,0 if orient==9 else orient-1)
        order,stats=order_tree(u,w,edges,groups,seed)
    else:order,stats=np.arange(75),dict(steps=0)
    tree=edges[order];q=q[:,order].copy()
    assert np.max(abs(decode(q,tree)-decode(z['angle_words'],edges)))<1.e-13
    u,y,e,g,h=derivatives(raw,q[76:],w,tree)
    del e
    H=raw.base-unpack(o.ravel()@y)
    g1,h1=prices1(q[:76],H,tree)
    del u,y
    g=np.vstack((g1,g));h=np.vstack((h1,h))
    protected=bool(sign_certificate(tree).all())
    log('start',spec=spec,shape=w.shape,stats=stats,safe=protected,edge_order=order)
    if L==15:
        if orient==9:
            from pair83 import design as pair_design
            x,ww,meta=pair_design(q,g,h,tree,w,groups,seed,steps,restarts,log)
        elif k<=8 or (k==10 and protected and steps>1):
            groups=chain.make_book(nf,seed,k,max(0,orient-1))
            x,ww,meta=chain.design(q,g,h,tree,w,groups,seed,rounds=steps,tries=restarts,weight1=.45,log=log)
        else:
            x,ww,meta=direct_sum(q,g,h,tree,w,nf,k,seed,steps,restarts)
    else:
        off=planted_shift(n)
        post,d,_=frame(q,tree,off)
        x=post^off;g*=d
        zval=VAL[x&63]
        if L==6:
            assert nf==1
            color=None if protected else ((off[:,:5]>>6)@(1<<np.arange(5)))
            x,rows,opts=six_fit(zval,h,g,m,steps,color)
            assert np.array_equal(x[:,:65],frame(q[rows],tree,off)[0][:,:65]^off[:,:65])
            check_six(x,opts['lanes'],m)
            meta=dict(six=opts['lanes'],trace=opts['trace'])
        else:
            assert L==12
            initial=soft_order(h,14-nf)
            if not protected:
                # For an unprotected order rotate all rows to the destination gauge first.
                new,d,_=frame(q[initial],tree,off)
                zval=VAL[(new^off)&63]
                x,_,trace=quad_fit(zval,h[initial],m,nf,cycles=0)
                rows=initial
            else:
                x,rows,trace=quad_fit(zval,h,m,nf,g,cycles=steps,order=initial)
            check_quad(x,m,nf)
            meta=dict(trace=trace)
        ww=w.reshape(-1,w.shape[-1])[rows[76:]-76].reshape(w.shape)
        meta.update(order=rows.tolist(),plans=[])
    meta.update(parent=digest(path),edge_order=order.tolist(),topology=stats,seed=seed,
        gauge=controls(n),gauge_seed=SEED,G16=G16,bank_size=16,frame='post_sign',L=L,m=m,nf=nf,spec=spec)
    off=planted_shift(n);pure(x^off)
    y=y_of(decode((x^off)[76:],tree),ww)
    e0=1000*np.linalg.norm(y.T@y-raw.M)
    log('projection',followers=nf,e2_mHa=e0,matching=meta['trace'])
    np.save(log.path/'H1.npy',h1[np.array(meta['order'][:76])],allow_pickle=False)
    del g,h,y
    if L==15 and greedy:
        x[76:]=refine(raw,x[76:],ww,tree,meta,log,rounds=greedy)
    return save_grid(log,x,ww,o,tree,meta,raw,initial_mHa=e0,stage_name=label)
if __name__=='__main__':
    raw=Raw();raw.dual()
    for s in sys.argv[2:]:run(raw,sys.argv[1],s)
    assert 'torch' not in sys.modules






