# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Data-dependent tree splits and legal topological priority orders."""
import numpy as np
import sys
if "apex" in sys.modules:
    from apex import splitmass, STEP, angles, dm, N
else:
    from physics import splitmass, STEP, angles, dm, N

def row_mass(u,w):
    r,b,c=w.shape
    v=u.reshape(r,b,N)
    gram=(v@v.transpose(0,2,1))**2
    z=w.transpose(0,2,1)@gram@w
    return np.maximum(np.einsum('ijk,ijk->ij',w@z,w).ravel(),0.)

def sample_price(h):
    return h/(1+(h/2.6e-8)**.385)

def leaf_order(edges):
    # Reverse the rotations to recover the binary tree and its leaf seriation.
    seq=[[j] for j in range(N)]
    for p,c in edges[::-1]:
        assert seq[p] and seq[c]
        seq[p]+=seq[c]
        seq[c]=[]
    assert sorted(seq[0])==list(range(N))
    return np.asarray(seq[0])

def skew_tree(u,w,balanced,discount=.35):
    """Minimize a sensitivity and grid-alignment surrogate over contiguous subtrees.

    Restrict the split ratio to avoid a long chain. Each split's local angular
    sensitivity depends on its descendants, independent of all ancestor signs.
    Absolute components give the same grid distance under sign changes.
    """
    order=leaf_order(balanced)
    strength=row_mass(u,w)
    sums=np.c_[np.zeros(len(u)),np.cumsum(u[:,order]**2,axis=1)]
    dp=np.zeros((N,N+1))
    cuts={}
    for length in range(2,N+1):
        gap=max(1,int(np.ceil(.25*length)))
        for i in range(N+1-length):
            j=i+length
            cut=np.arange(i+gap,j-gap+1)
            parent=np.maximum(0.,sums[:,j]-sums[:,i])
            h=4.*strength*parent
            p=sample_price(h)
            # Charge a fraction of the current rounding distance. The remaining
            # price models free-angle readjustment before the actual hard lock.
            ix=np.flatnonzero(p>1e-14)
            xa=sums[ix,i,None]; xb=sums[ix,j,None]
            m=sums[ix[:,None],cut]
            x=np.arctan2(np.sqrt(np.maximum(0.,xb-m)),np.sqrt(np.maximum(0.,m-xa)))/STEP
            penalty=(p[ix,None]*(12*(x-np.rint(x))**2-1)).sum(0)
            z=dp[i,cut]+dp[cut,j]+p.sum()+discount*penalty
            choice=z.argmin()
            cuts[i,j]=int(cut[choice]);dp[i,j]=z[choice]
    out=[]
    def visit(i,j,depth):
        if j==i+1: return int(order[i])
        k=cuts[i,j]
        a,b=sorted([visit(i,k,depth+1),visit(k,j,depth+1)])
        out.append((depth,a,b))
        return a
    assert visit(0,N,0)==0
    tree=np.array(sorted(out),dtype='<i8')[:,1:].copy()
    assert np.max(abs(dm.reconstruct_u_vectors(angles(u,tree)/np.pi,tree)-u))<1e-11
    return tree

def leader_order(u,w,edges):
    """Among ready rotations, prefer high total angular curvature first."""
    strength=row_mass(u,w)
    h=strength[:,None]*(u**2@splitmass(edges).T)
    cost=sample_price(4*h).sum(0)
    # Rotations that use either endpoint are ordered relative to that wire's
    # last appearance. Disjoint presently available rotations commute.
    parents=[]; latest={}
    for idx,edge in enumerate(edges):
        parents.append({latest[p] for p in edge if p in latest})
        for p in edge: latest[p]=idx
    order=[]
    while len(order)<len(edges):
        done=set(order)
        ready=[i for i in range(len(edges)) if i not in done and parents[i]<=done]
        order.append(max(ready,key=lambda i:(cost[i],-i)))
    order=np.array(order,int)
    assert np.array_equal(splitmass(edges)[order],splitmass(edges[order]))
    return order,cost[order].reshape(15,5).sum(1)

def stats(u,w,edges):
    h=row_mass(u,w)[:,None]*(u**2@splitmass(edges).T)
    theta=angles(u,edges)
    d=theta/STEP-np.rint(theta/STEP)
    return dict(max_depth=int(splitmass(edges).sum(0).max()),flat=float(h.sum()),
        price=float(sample_price(4*h).sum()),price_grid=float((sample_price(4*h)*12*d*d).sum()),
        raw_quadratic_mHa=float(2000*STEP*np.sqrt((h*d*d).sum())))

