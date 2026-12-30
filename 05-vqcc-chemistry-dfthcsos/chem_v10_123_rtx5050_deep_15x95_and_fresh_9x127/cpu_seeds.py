# #123 CPU Gram-form Adam for cold initialization.
# Adapted by #123 for read-only matrix and direct Windows CUDA dispatch.
# SPDX-License-Identifier: Apache-2.0
"""Mixed global and spatial pivoted-Cholesky starts on the packed metric."""
from chemistry import *
clock=time.monotonic
def pivots(M,k):
    # CPU BLAS, one column per pivot. Factor shape k x D for contiguous queries.
    a=np.empty((k,D))
    diag=M.diagonal().copy()
    for i in range(k):
        j=np.argmax(diag)
        if diag[j]<1.e-14:raise ValueError((i,diag[j]))
        a[i]=(M[j]-a[:i,j]@a[:i])/np.sqrt(diag[j])
        diag-=a[i]**2
    return a
def clusters(a,r,c):
    mats=full(a)
    prof=normalized(np.sum(mats*mats,axis=-1))
    norms=np.linalg.norm(a,axis=1)
    participation=np.sum(prof,axis=1)**2/N
    # Allocate high-norm delocalized modes across groups, then attach
    # locally supported modes by spatial overlap. Keep the global span.
    heads=np.argsort(-(norms*(.6+participation)))[:r]
    left=np.setdiff1d(np.arange(r*c),heads)
    order=left[np.argsort(-norms[left])]
    centers=prof[heads]
    for _ in range(10):
        jobs=[[h] for h in heads]
        ranks=np.argsort(-(prof[order]@centers.T))
        for idx,candidates in zip(order,ranks):
            for j in candidates:
                if len(jobs[j])<c:
                    jobs[j].append(idx)
                    break
        centers=normalized(np.stack([prof[g].mean(0) for g in jobs]))
    groups=np.array(jobs)
    assert np.array_equal(np.sort(groups.flatten()),np.arange(r*c))
    return groups
def seed_group(a,b,rng,iterations=9):
    c=len(a)
    # Orthogonal map taking the traces to a common positive value.
    trace=a[:,I==J].sum(1)
    v=normalized(normalized(trace)-np.ones(c)/np.sqrt(c))
    y=a-2*np.outer(v,v@a)
    for it in range(iterations+1):
        d,V=np.linalg.eigh(full(y))
        lam=d.clip(0)
        psd=(V*lam[:,None,:])@tr(V)
        Y=pack(psd)
        if it<iterations:y=align(a.T,Y.T).T
    # Greedy diverse atoms from the local PSD factors and from their mean.
    e,U=np.linalg.eigh(psd.mean(0))
    atoms=np.vstack((U.T,tr(V).reshape(-1,N)))
    score=np.r_[e*np.sqrt(c)*.72,lam.flatten()]
    chosen=[]
    for _ in range(b):
        k=score.argmax()
        if score[k]<=1e-10:break
        row=atoms[k]
        chosen.append(row)
        cross=np.abs(atoms@row)
        score[cross>.965]=0
        score*=1-.8*cross**6
    while len(chosen)<b:chosen.append(normalized(rng.normal(size=N)))
    u=np.array(chosen)
    w=(pack(u[:,:,None]*u[:,None,:])@Y.T).clip(1e-5)
    return u,w,Y
def initialize(r,b,c,seed=105):
    zero=clock()
    rng=np.random.default_rng(seed)
    a=pivots(np.load(ROOT.parent/'chem_v9_105_gpu_lm_shape_strike'/'M.npy',mmap_mode='r'),r*c)
    # #123 randomize spatial clustering by a small, Gram-preserving orthogonal mix of pivots.
    if seed!=105:
        left,right=rng.permutation(len(a)-1).reshape(2,-1)+1
        theta=rng.uniform(-.135,.135,size=(len(left),1))
        a[left],a[right]=np.cos(theta)*a[left]+np.sin(theta)*a[right],np.cos(theta)*a[right]-np.sin(theta)*a[left]
    groups=clusters(a,r,c)
    U,W,Y=map(np.stack,zip(*(seed_group(a[g],b,rng) for g in groups)))
    log('pivots',shape=[r,b,c],seconds=clock()-zero,global_first=groups[:,0].tolist())

    u,q,refy=[z.astype('f4') for z in (U,np.sqrt(W),full(Y))]
    m=[np.zeros_like(u),np.zeros_like(q)]
    h=[np.zeros_like(u),np.zeros_like(q)]
    lr=.04
    for i in range(1,801):
        if i in (251,451,651):lr*=.34
        w=q*q
        gram=u@tr(u)
        aux=refy@tr(u)[:,None]
        gu=2*((w@tr(w)*gram)@u-np.einsum('rbc,rcnb->rbn',w,aux))
        gq=2*q*((gram**2)@w-np.einsum('rbn,rcnb->rbc',u,aux))
        gu-=u*(u*gu).sum(-1,keepdims=True)
        for x,g,v,z in zip((u,q),(gu,gq),m,h):
            v+=.1*(g-v)
            z*=.999
            z+=.001*g*g
            x-=lr*math.sqrt(1-.999**i)/(1-.9**i)*v/(np.sqrt(z)+1e-9)
        u=normalized(u)
        if i in (1,200,400,600,800):log('seed_iteration',seed=seed,i=i,seconds=clock()-zero)
    del aux,refy
    u=normalized(u.astype(float))
    w=q.astype(float)**2
    y=tensor(u,w)
    M=np.load(ROOT.parent/'chem_v9_105_gpu_lm_shape_strike'/'M.npy',mmap_mode='r')
    w*=np.sqrt(np.vdot(y@M,y)/((y@y.T)**2).sum())
    y=tensor(u,w)
    file=ROOT/'restart'/f'cpu_seed_{seed}.npz'
    np.savez(file,u=u,w=w)
    log('cpu_seed',seed=seed,shape=list(w.shape),sha256=sha(file),initial_mHa=1000*np.linalg.norm(y.T@y-M),seconds=clock()-zero)
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    for seed in sys.argv[1:]:initialize(9,127,49,int(seed))
