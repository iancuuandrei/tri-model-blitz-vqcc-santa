# SPDX-License-Identifier: Apache-2.0
"""Make selected parity columns in each J=10 loader equal to free address parities.
For every row and loader, minimize the local price of each possible output
parity vector. Then choose a bijection of physical slots within each B group,
and separately within the one-body block. Move W along with the projectors.
"""
import numpy as np
from affine import STEP,N,target,curvature
from scipy.optimize import linear_sum_assignment
import json
def factors(k,m,seed):
    # k parity checks over low output bits. Every local map on the first k
    # bits of a word is triangular up to a row permutation, hence surjective.
    rng=np.random.default_rng(seed)
    P=np.zeros((m,6),np.uint8)
    for i in range(m):
        order=rng.permutation(k)
        for j in range(k):
            P[i,j]=(1<<order[j])|sum(int(rng.integers(2))<<l for l in order[:j])
        if k>1:
            P[i,k:]=rng.integers(1,1<<k,size=6-k)
    return P
def parity(q,P):
    values=np.zeros(len(q),np.uint8)
    for j in range(P.shape[1]):
        values^=np.bitwise_xor.reduce(((q>>j)&1)*P[:,j],axis=1)
    return values
def plan(q,g,h,k,P,allow_gain=False):
    # q and changes are represented in the canonical [-32,31] interval.
    # Alterations outside this interval would violate the duplicate sign bit.
    n,m=q.shape
    x=((q.astype(int)+64)%128)-64
    cost=np.full((n,1<<k),np.inf)
    cost[:,0]=0
    history=[]
    ix=np.arange(n)
    codes=np.arange(1<<k)
    word=np.arange(128,dtype=np.uint8)
    for j,p in enumerate(P):
        lookup=parity(word[:,None],p[None,:])
        old=lookup[q[:,j]]
        cand=cost.copy()
        arg=np.zeros_like(cand,dtype=np.int8)
        hop=max((1<<k)-1,2 if allow_gain else 1)
        for delta in [t for d in range(1,hop+1) for t in (d,-d)]:
            v=x[:,j]+delta
            jump=old^lookup[v%128]
            loss=h[:,j]*delta**2
            # Loss in units of (pi/64)^2. Only screen here. Check exact
            # FP64 Hamiltonians and physical gap before admitting a change.
            loss=loss+g[:,j]*delta/STEP if allow_gain else np.maximum(loss+g[:,j]*delta/STEP,.045*loss)
            loss[(v< -32)|(v>31)]=np.inf
            alt=cost[ix[:,None],codes[None,:]^jump[:,None]]+loss[:,None]
            take=alt<cand
            arg[take]=delta
            cand[take]=alt[take]
        cost=cand
        history.append((lookup,arg))
    assert np.isfinite(cost).all()
    return dict(cost=cost,old=parity(q,P),x=x,hist=history,k=k,P=P)
def realize(plan,need):
    x=plan["x"].copy()
    ix=np.arange(len(x))
    remain=plan["old"]^need
    for j in reversed(range(len(plan["hist"]))):
        lookup,arg=plan["hist"][j]
        delta=arg[ix,remain]
        remain^=lookup[x[:,j]%128]^lookup[(x[:,j]+delta)%128]
        x[:,j]+=delta
    assert np.all(remain==0)
    out=(x%128).astype("u1")
    assert np.array_equal(parity(out,plan["P"]),need)
    return out
def address(base,n,masks):
    return target(base,n,masks).dot((1<<np.arange(len(masks))).astype(np.int8)).astype(np.uint8)
def assign(plans,masks,base,block):
    size=len(plans[0]["old"])
    nblock=size//block
    n=np.arange(size)
    row=n[:,None]
    col=n.reshape(-1,block).repeat(block,axis=0)
    all_cost=np.zeros((size,block))
    tags=[]
    for p,m in zip(plans,masks):
        a=address(base,size,m)
        tags.append(a)
        all_cost+=p["cost"][row,p["old"][:,None]^a[col]]
    take=np.empty(size,dtype=int)
    for i,w in enumerate(all_cost.reshape(nblock,block,block)):
        _,ids=linear_sum_assignment(w.T)
        take[i*block:(i+1)*block]=i*block+ids
    val=float(all_cost[take,n%block].sum())
    return val,take,tags
def groups(q,g,h,counts,seed):
    out=[]
    for j,k in enumerate(counts):
        if not k: continue
        sl=slice(10*j,min(75,10*j+10))
        part=q[:,sl]
        P=factors(k,part.shape[1],seed+101*j+7*k)
        pkg=plan(part,g[:,sl],h[:,sl],k,P)
        pkg["j"]=j
        out.append(pkg)
    return out
def search(plans,b,tries,seed):
    rng=np.random.default_rng(seed)
    best=None
    for i in range(tries):
        A=rng.choice(np.arange(1,1<<(b.bit_length())),size=sum(p["k"] for p in plans),replace=False)
        # High address bits give additional phase choices in each block.
        if i%2: A|=rng.integers(1<<(11-b.bit_length()),size=len(A))<<b.bit_length()
        masks=np.split(A,np.cumsum([p["k"] for p in plans])[:-1])
        v,take,tags=assign(plans,masks,N,b)
        if best is None or v<best[0]: best=(v,take,tags,masks)
    return best
def edit(q,plans,take,tags,batch=10):
    out=q.copy()
    reverse=np.argsort(take)
    for p,a in zip(plans,tags):
        sl=slice(batch*p['j'],min(75,batch*p['j']+batch))
        out[:,sl]=realize(p,a[reverse])
    return out[take]
def verify(q,plans,masks,batch=10):
    rel=[]
    for p,m in zip(plans,masks):
        j=p["j"]; block=q[:,batch*j:batch*j+batch]
        assert np.array_equal(parity(block,p["P"]),address(0,len(q),m))
        rel.append(dict(loader_index=j,word_bit_masks=p["P"].tolist(),address_masks=m.tolist()))
    return rel
PROFILES=[
 (0,0,0,1,1,1,1,1),
 (0,1,1,1,1,1,2,1),
 (1,1,1,1,1,1,2,1),
 (1,1,1,2,2,2,2,1),
 (1,1,1,2,2,2,3,1),
 (1,1,1,2,2,2,3,2),
 (1,1,1,3,3,2,3,1),
 (1,1,1,3,3,3,3,1),
 (1,2,2,3,3,3,3,1),
 (1,2,2,3,3,3,3,2),
 (1,2,2,3,3,3,4,2)]
def screen(path):
    from gauge import gauge
    from resources import analyze
    with np.load(path,allow_pickle=False) as z:
        u,w,tree=z['U'],z['W'],z['tree_edges']
        q=gauge(z['angle_words'],tree)[0][N:]
    h=curvature(u,w,tree)
    for idx,counts in enumerate(PROFILES):
        parts=groups(q,np.zeros_like(h),h,counts,6027)
        bill,take,tags,masks=search(parts,w.shape[1],6,6060+idx)
        new=edit(q,parts,take,tags)
        assert np.array_equal(take//w.shape[1],np.arange(len(q))//w.shape[1])
        delta=(new.astype(int)-q[take].astype(int)+64)%128-64
        assert np.isclose(bill,(h[take]*delta**2).sum())
        for p,a in zip(parts,tags):
            j=p['j']
            assert np.array_equal(parity(new[:,10*j:10*j+10],p['P']),a)
        print(counts,sum(counts),float(bill),int(np.sum(delta!=0)),float(np.sqrt(19**2+4.e6*bill*STEP**2)))
if __name__=="__main__":
    import sys
    screen(sys.argv[1])
