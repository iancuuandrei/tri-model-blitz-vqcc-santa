# SPDX-License-Identifier: Apache-2.0
from lab138 import *
lib()
from lambda_floor_polish import context,hprime,read,factors
from onebody_residue import decode,match
from schur_fast import derivatives,schur_numpy
from orientation import frame
from shared_residue import parity
from scipy.optimize import linear_sum_assignment
frac=np.array([15,20,25,35,50])
targets=np.array([.95,.98,.99,.995])
def count(m):
    return ((np.cumsum(np.sort(m,axis=0)[::-1],0)[:,:,None]<m.sum(0)[None,:,None]*targets).sum(0)+1)
def masks(m):
    return np.argsort(-m,axis=0,kind='stable').argsort(axis=0)[None,:,:] < np.ceil(frac[:,None,None]*1.28)
def cluster(M,r,b):
    # Optimize a weighted sum of top-K masses by block assignment, then
    # select the best of several unsupervised Hellinger starts.
    a=len(M)
    blocks=[np.arange(76)]+[76+i*b+np.arange(b) for i in range(r)]
    h=np.arange(a)%128
    assert all(len(np.unique(h[ii]))==len(ii) for ii in blocks)
    p0=np.arange(a)
    def banks(p):
        y=np.zeros((128,15));np.add.at(y,h,M[p]);return y
    s=M.sum(0)
    weights=(M/s)**.5
    scale=weights.sum(1,keepdims=True)
    best=-1e30
    rng=np.random.default_rng(138)
    for it in range(6):
        order=rng.permutation(len(blocks))
        p=p0.copy()
        feat=weights/(scale+1e-30)**(.55+it*.07)
        x=np.zeros((128,15))
        for t in range(5):
            if t:x.fill(0);np.add.at(x,h,feat[p])
            for i in order:
                ids=blocks[i];hh=h[ids]
                if t:x[hh]-=feat[p[ids]]
                p[ids]=ids[linear_sum_assignment(-x[hh]@feat[ids].T)[1]]
                x[hh]+=feat[p[ids]]
        # Include the 98/99 percent coverage objective using concave
        # tail penalties. Exact reevaluation selects a local solution.
        for t in range(15):
            y=banks(p)/s
            mask=masks(y)
            score=(mask*y).sum()-.003*count(y)[:,:3].sum()
            if score>best:
                best=score;perm=p.copy()
            z=mask.sum(0)+(.1 if t<6 else .001)*np.log(1.e-10+y)
            last=p.copy()
            for i in rng.permutation(len(blocks)):
                ids=blocks[i];hh=h[ids]
                p[ids]=ids[linear_sum_assignment(-z[hh]@(M[ids]/s).T)[1]]
            if np.array_equal(last,p):break
    return perm,banks(perm),banks(p0)
def study(r):
    z,u,w,o,one=read(inputs[r])
    e=z['tree_edges'];q=z['angle_words']
    qc,_,sign=frame(q,e,0)
    assert not parity(qc).any()
    assert abs(decode(qc,e)-decode(q,e)*sign[:,None]).max()<2.e-14
    H=hprime(factors(u,w),o,context()[0])
    # Differentiate at the submitted words, including arbitrary
    # zero-subtree orientations. This is important at exact zero nodes.
    def tangent(words):
        x=np.zeros((len(words),76));x[:,0]=1.
        d=np.zeros((len(words),75,76))
        for j,(p,c) in enumerate(e):
            th=words[:,j]*np.pi/64
            co=np.cos(th);si=np.sin(th)
            x[:,c]=x[:,p]*si;x[:,p]*=co
            d[:,:j,c]=d[:,:j,p]*si[:,None];d[:,:j,p]*=co[:,None]
            d[:,j,p]=-x[:,c];d[:,j,c]=x[:,p]
        return x,d
    x,d=tangent(q[:76])
    ev=match(x,H)[0]
    s1=2*ev[:,None]**2*(np.einsum('ijk,ijk->ij',d,d)+np.einsum('ijk,ik->ij',d,x)**2)
    s2=np.vstack([schur_numpy(xi,wi,di) for (xi,di),wi in zip(map(tangent,np.split(q[76:],r)),w)])
    cached=np.load(G/f'waterfilling_trees/{r}_native_spectrum.npz')
    assert np.array_equal(e,cached['original'])
    compared=[abs(s1-cached['S1_submitted']).max(),abs(s2-cached['S2']).max()]
    edge=np.vstack([s1,s2])
    M=edge.reshape(len(q),15,5).sum(-1)
    assert M.min()>-1.e-10
    perm,Y,before=cluster(M,r,w.shape[1])
    K=masks(Y)
    wp=w.reshape(-1,w.shape[-1])[perm[76:]-76].reshape(w.shape)
    hm=np.arange(len(q))%128
    gm=np.maximum(-1,(np.arange(len(q))-76)//w.shape[1])
    assert np.array_equal(gm[perm],gm)
    assert np.array_equal(np.sort(perm),np.arange(len(q)))
    np.savez(f'rows{r}.npz',q=qc[perm],original=q,permuted=q[perm],perm=perm,W=wp,H2_I=z['H2_I'],e=e,edge=edge,M=M,bank=Y,stiff=K,frac=frac)
    occupied=np.bincount(hm)
    groups=[[int(i) for i in gm[hm==h] if i>=0] for h in range(128)]
    info=dict(shape=w.shape,A=len(q),source=str(inputs[r]),sha256=sha(inputs[r]),archive=sha(f'rows{r}.npz'),targets=targets,
        max_diff137=compared,row_K=count(M),bank_K=count(Y),unclustered_K=count(before),occupancy=occupied,groups=groups,
        row_Mtotal=M.sum(0),fractions=frac,tail_by_batch=1-(K*Y).sum(1)/Y.sum(0),
        stiff_count=K.sum(1)[:,0],stiff_ids=[[np.flatnonzero(m) for m in grid.T] for grid in K],
        soft_batch_order=[np.argsort(((~grid)*Y).sum(0),kind='stable') for grid in K],peak_bytes=peak())
    save(f'analysis{r}.json',info)
    print(r,compared,peak(),count(M).T,count(Y).T,np.round(info['tail_by_batch'],4),flush=True)
if __name__=='__main__':
    for r in inputs:study(r)
