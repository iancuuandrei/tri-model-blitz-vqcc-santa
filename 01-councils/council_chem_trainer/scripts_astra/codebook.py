"""CPU truth tables only. A constrained Q10 code with a priced reversible implementation.
No circuits and no model are emitted. The archived 1,024-row prefix is only a coding stress test."""
from ledger import *
from costs_prepare import SpinFreeData_V1
import math
rows=np.arange(1024); L=rows%32; H=rows//32
pure=np.column_stack([np.ones(1024,dtype=np.uint8),np.eye(32,dtype=np.uint8)[L,1:],np.eye(32,dtype=np.uint8)[H,1:]])
def canonical(q,edges):
    q=q.copy().astype(int);sg=np.zeros((len(q),76),dtype=int)
    for k in reversed(range(75)):
        p,c=edges[k]
        v=(q[:,k]*(1-2*(sg[:,p]^sg[:,c]))+64*sg[:,p])%128
        q[:,k]=v%64;sg[:,p]=v//64
    return q
def mixed(M,rng):
    # Decompose a matrix modulo additive pure functions, rotate its factorization over GF(2).
    G=M.reshape(32,32).copy(); G^=G[:1].copy();G^=G[:,:1].copy()
    a=[];b=[]
    while G.any():
        i,j=divmod(G.argmax(),32);x=G[:,j].copy();y=G[i].copy()
        a.append(x);b.append(y);G^=x[:,None]&y
    if len(a)>1:
        for i,j in rng.integers(len(a),size=(len(a)*5,2)):
            if i!=j:a[i]^=a[j];b[j]^=b[i]
    if len(a)%2:a.append(np.zeros(32,dtype=np.uint8));b.append(np.zeros(32,dtype=np.uint8))
    return [(a[i],b[i],a[i+1],b[i+1]) for i in range(0,len(a),2)]
def feature(args):
    a,b,c,d=args
    z=(a[H]&b[L])^(c[H]&d[L])
    prod=(a[H]^d[L])&(c[H]^b[L])
    # Pure corrections already lie in the two cached half-spaces.
    assert np.array_equal(z,prod^(a[H]&c[H])^(d[L]&b[L]))
    return z
def interpolate(X,Y,order):
    # Row-prioritized consistency via elementary column operations on X. Equal pivot priorities for all bits.
    F=X.copy();out=np.zeros_like(Y);rank=0;first=0
    for i in order:
        if not F[i].any():continue
        j=F[i].argmax();mask=F[:,j].astype(bool)
        F[mask]^=F[i].copy()
        out[mask]^=Y[i]^out[i]
        rank+=1;first+=int(i<76)
        if rank==F.shape[1]:break
    return out,rank,first
def make_basis(target,which,p,rng):
    for attempt in range(50):
        args=[]
        for j in which:args+=mixed(target[:,j],rng)
        if len(args)>p:continue
        while len(args)<p:args.append(rng.integers(2,size=(4,32),dtype=np.uint8))
        X=np.column_stack([feature(arg) for arg in args])
        B=np.column_stack((pure,X))
        _,_,r=interpolate(B[:76],target[:76],np.arange(76))
        if r==76:return X
    raise ArithmeticError('failed to span all 76 one-body addresses')
def price(r,c,J,nccx):
    obj=SpinFreeData_V1(r,127,c,76,10,7)
    a=obj.outer_state_prep_qubit_cost();b=obj.inner_state_prep_qubit_cost()
    q=int(a['persistent']+b['persistent']+7*J+max(54,a['temporary'],b['temporary']))
    h=int(obj.outer_state_prep()+obj.inner_state_prep()+obj.givens_rotations())
    score=46.92*q*(h+2*nccx)
    limit=math.ceil((195e6/q/46.92-h)/2)-1
    assert 46.92*q*(h+2*limit)<195e6<=46.92*q*(h+2*(limit+1))
    return dict(R=r,C=c,J=J,H=h,Q=q,CCX=nccx,limit=limit,conditional_score=score)
def addr(r):
    a=np.arange(76+r*127)
    if r==26:
        parity=np.array([v.bit_count()%2 for v in range(32)])
        flag=parity[(a>>7)&7]&parity[(a>>7)&25];a^=flag*(24<<7)
        a^=((a>>9)&1)*902;a^=((a>>11)&1)*3452;a=(a&511)|((a>>1)&512)
    else:a^=((a>>10)&1)*(1856 if r==13 else 1928)
    assert np.array_equal(a[:76],np.arange(76)) and a[76:].min()==76 and a.max()==1023
    x=a[76:].reshape(r,127)
    repeats=[(i,127-len(np.unique(g))) for i,g in enumerate(x) if len(np.unique(g))<127]
    assert r==14 or not repeats
    active=np.zeros((1024,1024),bool)
    for g in x:active[g[:,None],g]=1
    return a,dict(pairs=int(active.sum()),repeats=repeats,hist=np.bincount(np.bincount(x.ravel())[76:]))
def probe(J):
    z=np.load(samples['48_release'],allow_pickle=False);q0=z['angle_words'][:1024].astype(int)
    edges=z['tree_edges'];q=canonical(q0,edges)
    x,_=decode(q0,edges);y,_=decode(q,edges)
    assert np.max(abs(abs(np.sum(x*y,axis=1))-1))<2.e-14
    rng=np.random.default_rng(20261226+J);K=math.ceil(75/J)
    target=np.pad(q,((0,0),(0,J*K-75))).reshape(1024,K,J)
    bits=((target[...,None]>>np.arange(6))&1).astype(np.uint8)
    prev=np.zeros((1024,J,6),np.uint8);Xprev=np.empty((1024,0),np.uint8)
    deltas=[];actual=[];rc=[];pays=[];n_anchor=0
    # Incoming amplitude on the archived fixture determines address priority, excluding protected one-body rows.
    mass=np.zeros((1024,76));mass[:,0]=1;in2=np.zeros((1024,K*J))
    for k,(p,c) in enumerate(edges):
        in2[:,k]=mass[:,p];mass[:,c]=np.sin(q[:,k]*np.pi/64)**2*mass[:,p];mass[:,p]-=mass[:,c]
    for k in range(K):
        order=np.r_[np.arange(76),76+np.argsort(-in2[76:,k*J:(k+1)*J].sum(1))]
        desired=bits[:,k]^prev
        carry=(J==7 and k<K-1)
        if carry:
            desired[:,5:]=bits[:,k,5:] # absolute for lanes needing padding
            anchors=[0,5,6];budget=51
        elif J==7:anchors=[0,1,2,3];budget=66
        else:anchors=[0,1,2];budget=58
        X=make_basis(desired[:,:,5],anchors,budget,rng)
        primary=np.column_stack((pure,X,Xprev))
        trans,r,one=interpolate(primary,desired[:,:5].reshape(1024,-1),order)
        assert one==76
        col=prev.copy();col[:,:5]^=trans.reshape(1024,5,6)
        if carry:
            last,r0,one=interpolate(np.column_stack((pure,X)),desired[:,5:].reshape(1024,-1),order)
            assert one==76
            col[:,5:]=last.reshape(1024,2,6)
        elif J==7:col[:,5:]=0
        assert np.array_equal(col[:,anchors,5],bits[:,k,anchors,5])
        assert np.array_equal(col[:76],bits[:76,k])
        delta=col^prev
        # Independently re-solve against every one of the 1,024 transition rows.
        test,_,_=interpolate(primary,delta.reshape(1024,-1),np.arange(1024))
        assert np.array_equal(test,delta.reshape(1024,-1))
        n_anchor+=len(anchors);pays.append(Xprev.shape[1]+budget);rc.append(r)
        Xprev=X if carry else np.empty((1024,0),np.uint8)
        prev=col;actual.append(col);deltas.append(delta)
    packed=np.stack(actual,1);y2=(packed@2**np.arange(6)).reshape(1024,-1)[:,:75]
    new,_=decode(y2,edges)
    assert not packed.reshape(1024,-1,6)[:,75:].any()
    stats={}
    for r,c in [(26,16),(13,32),(14,30)]:
        mapping,stat=addr(r);state=np.zeros((len(mapping),J,6),np.uint8)
        for k in range(K):
            state^=deltas[k][mapping];assert np.array_equal(state,actual[k][mapping])
        for k in reversed(range(K)):
            state^=deltas[k][mapping];assert np.array_equal(state,actual[k-1][mapping] if k else np.zeros_like(state))
        stats[r]=dict(**stat,**price(r,c,J,sum(pays)+K*(52+2*(r==26))))
    return dict(J=J,loads=K,full_anchor_planes=n_anchor,transition_ranks=rc,mixed_counts=pays,
                prefix_exact=np.all(y2[:76]==q[:76]),equal_two_words=np.mean(y2[76:]==q[76:]),
                bit_mismatch=np.mean(packed[76:].reshape(948,-1,6)[:,:75]!=bits[76:].reshape(948,-1,6)[:,:75]),
                median_projector_overlap=np.median(np.sum(x[76:]*new[76:],axis=1)**2),
                pricing=stats)
if __name__=='__main__':
    out=[probe(j) for j in (7,5)]
    print(out,peak());save('codebook.json',dict(probes=out,peak=peak()))
