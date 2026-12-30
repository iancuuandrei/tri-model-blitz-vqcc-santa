# SPDX-License-Identifier: Apache-2.0
"""Joint reverse Givens merges and 1-body quantization on a fixed two-body fit."""
import numpy as np
from shared_residue import validate,check,chart,plan,depths,fit,suffix_order,parity
from onebody_residue import assign,anneal,decode,evaluate,match
from lambda_floor_polish import ROOT,pack,full,metrics,factors,context,hprime
from scipy.linalg import cho_factor,cho_solve

def layout(k,mixed=False):
    if k%5 or not 0<=k<=70:raise ValueError('expected 0 to 70 in batches of 5')
    n=k//5
    two=n//4 if mixed else 0
    return plan(k,levels=[1]*(n-2*two)+[2]*two)

def banks(count):
    a=np.arange(count)//16
    car=(a[:,None]>>np.arange(5))&1
    with np.load(ROOT/'checkpoints/100.npz') as z:
        car[:80]=parity(z['angle_words'][:min(count,80),:5])
    return car

def masses(u,w):
    # Tangent stiffness before eliminating weights is proportional to
    # w_b^T(W^T (U U^T)^2 W) w_b * incoming amplitude squared.
    G=(u@u.swapaxes(1,2))**2
    scale=(w*(w@(w.swapaxes(1,2)@G@w))).sum(2)
    return scale/scale.sum()

def build(H,u,w,lev,alpha=.22,seed=110,bits=7,stochastic=.035):
    """Price a parent and child together during reverse elimination.
    Use an incremental lane DP for mod 2. At mod 4 use a magnitude chart
    as a surrogate and recompute the signed, carrier-aware projection later.
    """
    val,V=np.linalg.eigh(H)
    v=abs(V.copy())
    wt=val**2/(val@val)
    m2=np.einsum('rb,rbj->j',masses(u,w),u*u)
    m1=v**2@wt
    rng=np.random.default_rng(seed)
    alive=np.ones(76,bool)
    ia,ib=np.triu_indices(76,1)
    d=depths(lev)
    suffix=[]
    residue=np.arange(1<<int(d.max()))
    costs=np.zeros((5,len(residue),76))
    unit=(1<<(bits-1))/np.pi
    for j in range(74,-1,-1):
        ids=np.flatnonzero(alive[ia]&alive[ib])
        a,b=ia[ids],ib[ids]
        stage=1<<d[j]
        proxy=(1-alpha)*(m1[a]+m1[b])+alpha*(m2[a]+m2[b])
        if len(a)>60:
            k=np.argpartition(proxy,59)[:60]
            a,b=a[k],b[k]
        va,vb=v[a],v[b]
        angle=np.arctan2(vb,va)*unit
        mass=va*va+vb*vb
        lane=costs[j%5]
        if stage==1:
            loss=(mass*(angle-np.rint(angle))**2)@wt
        else:
            dx=angle[:,None]-residue[None,:,None]
            new=lane[None]+mass[:,None]*(dx-stage*np.rint(dx/stage))**2
            loss=(new.min(1)-lane.min(0))@wt
        # A mild mass term controls the depth of the final balanced prefix.
        s=(1-alpha)*(.30*(m1[a]+m1[b])+8.4*loss/(stage*stage))+alpha*(m2[a]+m2[b])
        k=np.argmin(s*rng.uniform(1-stochastic,1+stochastic,len(a)))
        if stage>1:lane[:]=new[k]
        p,c=a[k],b[k]
        if p!=0 and (m1[p]<m1[c]):p,c=c,p
        suffix.append((p,c))
        alive[c]=False
        v[p]=np.sqrt(mass[k]);m1[p]+=m1[c];m2[p]+=m2[c]
    e=validate(suffix[::-1])
    # Other orders are only considered when the commutation constraints
    # and direct residue fits on both objectives permit them.
    _,a,_=chart(V.T,e,bits=bits)
    _,b,_=chart(u.reshape(-1,76),e,bits=bits)
    joint=(1-alpha)*(wt@a)+alpha*(masses(u,w).ravel()@b)
    perm=suffix_order(e,joint)
    return e,e[perm]

def price(H,u,w,e,car,lev,alpha,bits=7):
    val,V=np.linalg.eigh(H)
    a=val**2/(val@val)
    b=masses(u,w).ravel()
    parts=[]
    for r,wt,c in ((V.T,a,car[:76]),(u.reshape(-1,76),b,car[76:])):
        x,s,m=chart(r,e,c,bits)
        _,_,loss=fit(x,s,m,lev,bits)
        parts.append(wt@loss)
    return float((1-alpha)*parts[0]+alpha*parts[1]),[float(z) for z in parts]

def choose(H,u,w,lev,car,seed=110,bits=7,alpha=.22):
    candidates=[]
    for i,rate in enumerate((alpha,.08,.42)):
        for edge in build(H,u,w,lev,rate,seed+i,bits):
            score,parts=price(H,u,w,edge,car,lev,alpha,bits)
            candidates.append((score,parts,edge))
    return min(candidates,key=lambda x:x[0])

def rotate_pairs(H,e,car,lev,bits=7,tol=.012):
    """Select disjoint close same-sign eigenpairs. Compare exact pair
    contributions including the eigenvalue mismatch for each trial."""
    val,V=np.linalg.eigh(H)
    q,idx=assign(H,e,car,lev,bits)
    inv=np.argsort(idx)
    taken=set();pairs=[]
    for i in np.argsort(np.diff(val)):
        if val[i+1]-val[i]>tol or val[i]*val[i+1]<=0 or i in taken or i+1 in taken:continue
        pairs.append([i,i+1]);taken.update((i,i+1))
    if not pairs:return q,[]
    pairs=np.asarray(pairs)
    rows=inv[pairs];vec=V.T[pairs];ev=val[pairs]
    t=np.arange(-15,16)*np.pi/64
    rot=np.stack((np.cos(t),-np.sin(t),np.sin(t),np.cos(t)),1).reshape(-1,2,2)
    trial=rot[:,None]@vec[None]
    x,s,m=chart(trial,e,car[rows],bits)
    words=fit(x,s,m,lev,bits)[0]
    v=decode(words.reshape(-1,75),e,bits).reshape(trial.shape)
    cost=(((v@v.swapaxes(-1,-2))**2-2*(v@vec.swapaxes(-1,-2))**2)*
          ev[:,:,None]*ev[:,None,:]).sum((-2,-1))
    k=cost.argmin(0)
    q[rows]=words[k,np.arange(len(rows))]
    return q,[[int(i),int(j),float(z)] for (i,j),z in zip(pairs,t[k]) if z!=0]

def bend_packed(one,H,w,o,y,g0,limit,ridge=.0005):
    val,V=np.linalg.eigh(H)
    ev,idx=match(one,H)
    V=V.T[idx]
    P=pack(one[:,:,None]*one[:,None,:])
    diag=y@pack(V[:,:,None]*V[:,None,:]).T
    A=y-diag@P
    E=ev@P-pack(H)
    gram=A@A.T
    gram.flat[::len(gram)+1]+=ridge
    g=o.ravel()+2*diag[:,ev<0].sum(1)
    b=o+w.sum(1)
    dl=(.5*(np.sign(b)*abs(w).sum(1)+b)).ravel()-diag@np.sign(ev)
    c=cho_factor(gram,overwrite_a=True,check_finite=False)
    constraint=np.stack((g,dl),axis=1)
    z=cho_solve(c,np.column_stack((-A@E,constraint)),check_finite=False)
    step=z[:,0]
    step-=z[:,1:]@np.linalg.lstsq(constraint.T@z[:,1:],constraint.T@step,rcond=1e-12)[0]
    step*=min(1.,.09/max(1e-30,np.linalg.norm(step)))
    delta=full(step@y)
    best=np.linalg.norm(E)
    out=H,o,0.
    for scale in (1.,.65,.4,.25,.15,.1,.06,.03,.015,.007):
        h=H-scale*delta; a=o+scale*step.reshape(o.shape)
        score=metrics(h,w,a,g0,one)
        if score['E_gap']<=3.914898 or score['lambda_eff']>=limit:continue
        loss=score['e1_mHa']*.001
        if loss<best:
            best=loss
            out=h,a,float(scale*np.linalg.norm(step))
    return out

def solve_one(H,e,car,lev,w,o,y,g0,bits=7,seed=110,rounds=48,rotate=True,limit=46.9998):
    if rotate:q,angles=rotate_pairs(H,e,car,lev,bits)
    else:q,angles=assign(H,e,car,lev,bits)[0],[]
    n=0
    def run(x,count,pairs,temp=0.):
        nonlocal n
        n+=1
        return anneal(x,e,car,lev,H,count,pairs,temp,temp*.008,seed+n,bits=bits)[:2]
    q,loss=run(q,18,40)
    for t in (4.e-7,1.3e-7):
        a,_=run(q,rounds,12,t*4.**(7-bits))
        a,l=run(a,19,55)
        if l<loss:q,loss=a,l
    fixed=loss*1e3
    for i in range(4):
        H,o,norm=bend_packed(decode(q,e,bits),H,w,o,y,g0,limit)
        if not norm:break
        q,loss=run(q,14,48)
    one=decode(q,e,bits)
    result=metrics(H,w,o,g0,one)
    result.update(check(q,lev,car,bits),rotations=angles,fixed_offset_mHa=float(fixed))
    return q,o,result
