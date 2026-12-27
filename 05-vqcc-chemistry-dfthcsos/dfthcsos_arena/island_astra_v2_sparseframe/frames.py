"""Sparse and shared frames, projected pure THC and stacked small-block fits."""
from pathlib import Path
import json,time
import numpy as np
from mathframe import (N,D,P,Q,S,CACHE,unit,hard,decode,encode,unpack,reference,sample,project,
                       gram_error,rotate_project)
from descent import loss_grad,gradient

def local_tree(u):
    """Prim's algorithm on minus the cosine of orbital magnitude profiles."""
    weights=unit(abs(u.reshape(-1,N).T))
    sim=weights@weights.T
    chosen=np.zeros(N,bool); chosen[0]=True
    order=[]
    for _ in range(N-1):
        a,b=np.unravel_index(np.argmax(np.where(chosen[:,None]&~chosen[None,:],sim,-1)),sim.shape)
        order.append((a,b)); chosen[b]=True
    return np.asarray(order)

def free(u,tree,bits=10):
    z=encode(u,tree,bits)
    v,live=decode(z,tree,bits,live=True)
    return dict(stars=int(np.sum(~live)),fraction=float(np.mean(~live)),edges_per_row=float(np.mean(np.sum(~live,axis=1))),
                quantized_max_support=int(np.count_nonzero(v,axis=1).max()))

def minimize_scalar(t,u,w):
    x=w.swapaxes(1,2)@project(u)
    flat=x.reshape(-1,D)
    z=flat.T@flat
    a=float(np.sum(z*t,dtype=float)/np.sum(z*z,dtype=float))
    f=z*max(a,0)-t
    return float(np.sqrt(np.sum(f*f,dtype=float))),w*np.sqrt(max(a,0))

def iht(t,source,w,k,tree,nsteps=3):
    """Projected gradient with a support-changing hard top-k projection."""
    u=hard(source,k).astype(np.float32)
    tf=t.astype(np.float32)
    loss,trial=minimize_scalar(tf,u,w.astype(np.float32))
    w=trial.astype(np.float32)
    losses=[loss]; eta=.08
    original=u.copy()
    for _ in range(nsteps):
        _,p,y,f=loss_grad(tf,u,w)
        g,d,_=gradient(f,p,y,w,u)
        g-=np.sum(g*u.reshape(-1,N),axis=1,keepdims=True)*u.reshape(-1,N)
        direction=g/np.maximum(d[:,None],1.e-10)
        direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True)*.2,1.0)
        candidate=hard(u-eta*direction.reshape(u.shape),k)
        alt,wt=minimize_scalar(tf,candidate,w)
        if alt<loss:
            u=candidate;w=wt.astype(np.float32);loss=alt;eta*=1.33
        else:eta*=.4
        losses.append(alt)
    assert np.count_nonzero(u,axis=2).max()<=k
    final=gram_error(t,unit(u.astype(float)),w.astype(float))
    return dict(k=k,projected_trials=losses,error_2=final,changed_support=int(np.sum((u!=0)!=(original!=0))),
                mst=free(u,local_tree(u)),balanced=free(u,tree))

def lloyd(t,u,w,n,iters=3):
    # Sign-invariant dictionary, weighted by the local Frobenius sensitivity.
    v=u.astype(np.float32).reshape(-1,N)
    M=w@w.swapaxes(1,2); G=(u@u.swapaxes(1,2))**2
    leverage=np.sum((M@G)*M,axis=-1).ravel()
    centers=v[np.argsort(-leverage)[:n]].copy()
    for step in range(iters+1):
        scores=v@centers.T
        idx=np.argmax(abs(scores),axis=1)
        if step==iters:break
        signed=np.sign(scores[np.arange(len(v)),idx])
        sums=np.zeros_like(centers)
        np.add.at(sums,idx,v*(leverage*signed)[:,None])
        mask=np.linalg.norm(sums,axis=1)>1.e-15
        centers[mask]=unit(sums[mask])
    quant=unit(centers[idx].astype(float)).reshape(u.shape)
    err,_=minimize_scalar(t,quant,w)
    return dict(codebook=n,used=len(np.unique(idx)),cross_group_reuse=int(np.sum([len(np.unique(np.flatnonzero(idx==j)//u.shape[1]))>1 for j in np.unique(idx)])),error_2=err)

def subspace(u,t,c,need_grad=True):
    """Best rank-c PSD coefficient matrix for a one-group frame."""
    a=project(u); g=a@a.T
    d,v=np.linalg.eigh(g)
    q=v[:,d>1.e-10]/np.sqrt(d[d>1.e-10])
    ta=a@t
    e,s=np.linalg.eigh(q.T@(ta@a.T)@q)
    h=q@s[:,::-1][:,:c]
    w=h*np.sqrt(np.maximum(0,e[::-1][:c]))
    if w.shape[1]<c:w=np.pad(w,((0,0),(0,c-w.shape[1])))
    obj=np.sum(t*t)-np.sum(np.maximum(0,e[::-1][:c])**2)
    if not need_grad: return float(np.sqrt(max(obj,0))),w
    m=w@w.T
    ma=m@a
    adj=m@(g@ma-ta)
    grad=(unpack(adj)@u[:,:,None])[:,:,0]
    grad-=(grad*u).sum(1,keepdims=True)*u
    scale=np.sum(ma*ma,axis=1)
    step=grad/np.maximum(scale[:,None],1.e-10)
    step/=np.maximum(np.linalg.norm(step,axis=1,keepdims=True),1.)
    return float(np.sqrt(max(obj,0))),w,step

def thc(t,source,w,b,c,steps):
    # Spread the initialization across groups using best leverage within rank.
    m=w@w.swapaxes(1,2)
    g=(source@source.swapaxes(1,2))**2
    strengths=np.sum((m@g)*m,axis=2).ravel()
    u=source.reshape(-1,N)[np.argsort(-strengths)[:b]]
    base,w,step=subspace(u,t,c)
    hist=[base]
    eta=.13
    for _ in range(steps):
        nxt=unit(u-eta*step)
        score,weights,direction=subspace(nxt,t,c)
        hist.append(score)
        if score<base:
            u,w,step=nxt,weights,direction
            base=score;eta=min(eta*1.6,.68)
        else:eta*=.5
    return dict(shape=[1,b,c],projected_trials=hist,error_2=gram_error(t,u[None],w[None]))

def stack(t,e,v,r,b,c):
    """Real eigenmode initialization with a learned shared span in each group."""
    use=r*c
    indices=np.arange(use).reshape(c,r).T
    # In each group pool the principal orbital directions of its c target modes.
    base=v[:,:use].T.astype(float)*np.sqrt(e[:use,None])
    eig,vec=np.linalg.eigh(unpack(base))
    us=[];ws=[]
    for block in indices:
        ev=eig[block].ravel()
        cand=vec[block].swapaxes(1,2).reshape(-1,N)
        positions=np.argsort(-abs(ev))[:b]
        u=cand[positions]
        frame=project(u)
        w=np.linalg.solve((u@u.T)**2+1.e-7*np.eye(b),frame@base[block].T)
        us.append(u);ws.append(w)
    u=np.array(us); w=np.array(ws)
    err,w=minimize_scalar(t,u,w)
    return dict(shape=[r,b,c],error_2=float(err),RBC=r*b*c)

def run():
    t,_,_=reference();u,w,o,tree=sample()
    wm,_=rotate_project(u,w,o,34)
    with np.load(CACHE/'femoco_h2s_eigs.npz') as data:
        e,v=data['eigs'],data['vecs']
    results=dict(sparse=[],codebook=[],pure_thc=[],blocks=[])
    start=time.time()
    def log(kind,item):
        results[kind].append(item)
        Path('frame_probes.json').write_text(json.dumps(results,indent=2)+'\n')
        print(round(time.time()-start,1),kind,item,flush=True)
    for k in (12,16,8,4):
        log('sparse',iht(t,u,wm,k,tree,nsteps=5 if k==12 else 3))
    for k in (280,450,1024,2048):
        log('codebook',lloyd(t,u,wm,k))
    for b,c in [(280,320),(320,320),(436,320)]:
        log('pure_thc',thc(t,u,wm,b,c,6))
    for r,b,c in [(10,20,32),(12,16,28),(16,16,22),(8,24,42),(32,8,16),(40,8,12),(32,16,16),
                  (80,8,4),(160,12,2),(320,16,1),(320,16,4),
                  (2,180,160),(3,124,128),(4,96,96),(5,60,60),(6,60,60),(6,140,96)]:
        log('blocks',stack(t,e,v,r,b,c))
    for k in (5,6,7,9,10,11,13,14,15):
        log('sparse',iht(t,u,wm,k,tree,nsteps=2))

if __name__=='__main__':run()
