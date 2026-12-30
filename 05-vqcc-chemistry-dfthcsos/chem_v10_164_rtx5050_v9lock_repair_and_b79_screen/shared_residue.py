# SPDX-License-Identifier: Apache-2.0
"""Givens trees, carrier charts, legal reordering and free modular lane codes.

All angles here use real word units. A bank fixes the XOR of the two high
bits per lane. Resolve signs BEFORE fitting modular low bits.
"""
import numpy as np
from itertools import permutations

def validate(edges):
    edges=np.asarray(edges)
    n=len(edges)+1
    if edges.shape!=(n-1,2) or edges.dtype.kind not in 'iu':
        raise ValueError('integer (parent, child) array required')
    seen={0}
    for p,c in edges:
        if p not in seen or c in seen or not 0<=c<n:
            raise ValueError('invalid tree order or vertex')
        seen.add(c)
    return edges.astype(int)

def parity(words,bits=7):
    return ((words>>(bits-1))^(words>>(bits-2)))&1

def chart(rows,edges,carrier=None,bits=7):
    """Inverse rotations. Pick the sign of each incoming subtree from its
    surviving parent. Root sign is immaterial to outer products.
    Return continuous centered angles, squared incoming amplitudes and
    per-angle integer chart centers. An exact endpoint may need clipping.
    """
    edges=validate(edges)
    v=np.array(rows,dtype=float,copy=True)
    if v.shape[-1]!=len(edges)+1:
        raise ValueError('row dimension does not match tree')
    x=np.empty(v.shape[:-1]+(len(edges),))
    strength=np.empty_like(x)
    carrier=np.zeros(5,int) if carrier is None else np.asarray(carrier,int)
    if carrier.shape[-1]!=5 or np.any((carrier<0)|(carrier>1)):
        raise ValueError('need five binary carrier bits')
    mid=np.broadcast_to(carrier[...,np.arange(len(edges))%5],x.shape)*(1<<(bits-1))
    for k in reversed(range(len(edges))):
        p,c=edges[k]
        a,b=v[...,p],v[...,c]
        length=np.hypot(a,b)
        direction=np.where(a<0,-1.,1.)
        x[...,k]=np.arctan2(direction*b,abs(a))*((1<<(bits-1))/np.pi)
        strength[...,k]=length**2
        v[...,p]=length*direction*np.where(mid[...,k]==0,1,-1)
    return x,strength,mid

def plan(relations,K=75,levels=None):
    """Nondecreasing transition depths, one per full five-lane boundary.
    Custom levels may be shorter than the table, aligned to the end.
    """
    t=K//5-1
    if relations<0 or relations%5 or t<0:
        raise ValueError('expected complete five-lane relations')
    if levels is None:
        steps=relations//5
        d=1 if steps<=8 else (2 if steps<=2*t else 3)
        count=min(t,(steps+d-1)//d)
        if count==0:
            levels=[]
        else:
            lo,rem=divmod(steps,count)
            levels=[lo]*(count-rem)+[lo+1]*rem
    a=np.asarray(levels,dtype=int)
    if len(a)>t or (a<0).any() or (a>3).any() or (np.diff(a)<0).any() or 5*a.sum()!=relations:
        raise ValueError('inconsistent transition depths')
    return np.pad(a,(t-len(a),0))

def depths(levels,K=75):
    """A word must satisfy the larger of its two neighboring moduli."""
    a=np.asarray(levels,int)
    if a.shape!=(K//5-1,) or (np.diff(a)<0).any():
        raise ValueError('invalid transition layout')
    return np.r_[np.zeros(K%5,int),np.repeat(np.r_[a,a[-1] if len(a) else 0],5)]

def check(words,levels,carrier,bits=7):
    q=np.asarray(words)
    if q.dtype.kind not in 'iu' or np.any((q<0)|(q>=(1<<bits))):
        raise ValueError('nonphysical words')
    k=q.shape[-1]
    if np.any(parity(q,bits)!=np.asarray(carrier)[...,np.arange(k)%5]):
        raise AssertionError('carrier mismatch')
    b=q[...,k%5:].reshape(-1,k//5,5)
    delta=b[:,1:]^b[:,:-1]
    masked=delta & ((1<<np.asarray(levels,dtype=np.int64))[None,:,None]-1)
    if masked.any():
        raise AssertionError('nonzero low XOR')
    return dict(nonzero_masked_xor=int(np.count_nonzero(masked)),
                tested_bit_relations=int(5*np.sum(levels)*len(b)),
                carrier_errors=0,checked_carrier_bits=int(q.size))

def fit(x,weight,mid,levels,bits=7):
    """Exact separable squared-error optimum for fixed chart/order.
    A full-depth residue labels its shorter prefixes as well.
    """
    x=np.asarray(x,float)
    weight=np.broadcast_to(weight,x.shape)
    k=x.shape[-1]
    d=depths(levels,k)
    limit=1<<(bits-2)
    if d.max()>bits-1 or (weight<0).any():
        raise ValueError('unrepresentable modulus or negative weight')
    y=np.clip(np.rint(x),-limit,limit-1).astype(int)
    res=np.zeros(x.shape[:-1]+(5,),int)
    for lane in range(5):
        ix=np.flatnonzero((np.arange(k)%5==lane)&(d>0))
        if not len(ix):
            continue
        stride=1<<d[ix]
        best=np.full(x.shape[:-1],np.inf)
        take=y[...,ix]
        for r in range(1<<int(d.max())):
            lo=-limit+((r+limit)%stride)
            hi=limit-1-((limit-1-r)%stride)
            option=np.clip(r+stride*np.rint((x[...,ix]-r)/stride),lo,hi)
            loss=(weight[...,ix]*(option-x[...,ix])**2).sum(-1)
            improve=loss<best
            take=np.where(improve[...,None],option,take)
            res[...,lane]=np.where(improve,r,res[...,lane])
            best=np.minimum(best,loss)
        y[...,ix]=take
    return (y+mid)%(1<<bits),res,(weight*(y-x)**2).sum(-1)

def _requirements(e):
    # Each edge consumes the surviving amplitude at its parent. Keep sibling
    # order too so all reordered products commute on the prepared state.
    last={0:-1}
    prior=[]
    for j,(p,c) in enumerate(e):
        prior.append(last[p])
        last[p]=last[c]=j
    return np.array(prior)

def suffix_order(edges,importance):
    e=validate(edges)
    cost=np.asarray(importance,float)
    if cost.shape!=(len(e),):
        raise ValueError('one importance per edge')
    prior=_requirements(e)
    todo=set(range(len(e)))
    order=[]
    while todo:
        blocked={prior[j] for j in todo}
        chosen=min(todo-blocked,key=lambda j:(cost[j],-j))
        order.append(chosen)
        todo.remove(chosen)
    return np.array(order[::-1])

def optimize(rows,edges,stiffness,carriers,levels,bits=7,passes=2,initial=None):
    """Reverse leaf peeling followed by legal five-slot batch search.
    Fixed-carrier inverse signs are recomputed for EVERY trial. Rank permutations
    by conditional damage, then guard by the full objective.
    """
    edges=validate(edges)
    weight=np.asarray(stiffness).reshape(-1,len(edges))
    prior=_requirements(edges)
    perm=suffix_order(edges,weight.sum(0)) if initial is None else np.array(initial,copy=True)
    def legal(order):
        pos=np.argsort(order)
        return (pos[prior[prior>=0]]<pos[prior>=0]).all()
    if sorted(perm)!=list(range(len(edges))) or not legal(perm):
        raise ValueError('bad initial order')
    carriers=np.broadcast_to(carriers,(len(rows),5))
    def solve(order,idx=slice(None)):
        x,_,mid=chart(rows[idx],edges[order],carriers[idx],bits)
        q,r,loss=fit(x,weight[idx][:,order],mid,levels,bits)
        return loss.sum(),q,r
    best,q,r=solve(perm)
    start=best
    k=len(edges)
    # Fast conditional matching surrogate using the current residue,
    # followed by exact minimization over residues for each shortlisted move.
    for _ in range(passes):
        changed=False
        for j in range(k-5,-1,-5):
            d=depths(levels,k)[j]
            if not d:
                break
            x,_,_=chart(rows,edges[perm],carriers,bits)
            stride=1<<d
            delta=x[:,j:j+5,None]-r[:,None,(j+np.arange(5))%5]
            damage=(delta-stride*np.rint(delta/stride))**2
            cost=(damage*weight[:,perm[j:j+5],None]).sum(0)
            variants=sorted(permutations(range(5)),key=lambda p:sum(cost[p[i],i] for i in range(5)))
            trials=0
            origin=perm.copy()
            for p in variants:
                candidate=origin.copy()
                candidate[j:j+5]=origin[j+np.asarray(p)]
                if np.array_equal(candidate,origin) or not legal(candidate):
                    continue
                loss,cq,cr=solve(candidate)
                if loss<best:
                    best,q,r,perm=loss,cq,cr,candidate
                    changed=True
                trials+=1
                if trials>=3:
                    break
        if not changed:
            break
    return dict(words=q,residues=r,order=perm,edges=edges[perm],before=float(start),
                after=float(best),**check(q,levels,carriers,bits))
