# SPDX-License-Identifier: Apache-2.0
"""M16 projection. Interpolate the mixed part, leave ALL pure-high values
unconstrained by absorbing their syndromes in alternating plane products."""
from bench import *
def inverse(cols):
    S=Lin((x,1<<i) for i,x in enumerate(cols))
    return [S.solve(1<<j) for j in range(len(cols))]
def symplectic(rows):
    # Decompose a nonsingular alternating matrix into symmetric outer pairs.
    rows=rows[:];v=[]
    while len(v)<len(rows):
        if not any(rows):return
        p=next(i for i,x in enumerate(rows) if x)
        a=rows[p];b=rows[ix(a)]
        for j in each(a):rows[j]^=b
        for j in each(b):rows[j]^=a
        v.extend((a,b))
    return v
def absorb(bank,h,p,coords,seed):
    # A product contributes h_i h_j modulo S. Solve this linear system
    # for the off-diagonal entries before factoring the alternating matrix.
    n=len(h);ij=[(i,j) for i in range(n) for j in range(i)]
    D=Lin((x,0) for x in bank.live.values())
    free=[]
    for k,(i,j) in enumerate(ij):
        v,r=D.reduce(h[i]&h[j],1<<k)
        if v:D.add(v,r)
        else:free.append(r)
    init=D.solve(p);rng=random.Random(seed)
    for trial in range(1,6001):
        m=init^dot(rng.getrandbits(len(free)),free)
        rows=[0]*n
        for k in each(m):
            i,j=ij[k];rows[i]^=1<<j;rows[j]^=1<<i
        V=symplectic(rows)
        if V is None:continue

        # Columns of V specify the high forms. The matched low forms
        # are the rows (not the columns) of the inverse.
        inv=inverse(V)
        L=[sum(1<<coords[j] for j in range(n) if inv[j]>>i&1) for i in range(n)]
        low=0
        for i in range(0,n,2):
            for a in each(L[i]):
                for b in each(L[i+1]):low^=1<<(a|b)
        if low&~sum(1<<i for i in coords):continue
        return [dot(x,h) for x in V],L,low,trial
    raise ValueError('no symplectic completion')
def decode(t,H):
    out=np.zeros((H*16,5),np.uint8)
    for j,row in enumerate(t):
        for l,v in enumerate(anf(row)):
            out[l::16,j//7]|=np.unpackbits(np.frombuffer(v.to_bytes(16,'little'),np.uint8),bitorder='little')[:H]<<(j%7)
    return out
M12=[1,2,3,4,5,6,7,8,10,12,14,15]
M10=[1,2,3,4,5,6,7,8,10,12]
def source(A,k):
    # Use a fixed periodic extension of the *transition*, never claim that
    # these additional rows are fitted chemistry.
    a,c=real(F100,k)
    idx=np.arange(A)
    idx[1473:1488]=1472
    idx[1488:]-=1488
    return a[idx],c[idx]
def design(A,k,coords,K,seed=108):
    prev,nxt=source(A,k);ref=prev^nxt
    H=(A+15)//16;t=tensor(ref)
    g=factor(t);high=[r[0] for r in t]
    pivot=[]
    for i,(r,o) in enumerate(g):
        j=next(j for j in each(o) if all((p>>j)&1==0 for h,(_,p) in enumerate(g) if i!=h))
        pivot.append(high[j])
        accumulate(high,high[j],o)
    # Force the inactive pure-high combinations to lie in the cache.
    needed=[]
    B=Lin()
    for x in high:
        if B.add(x):needed.append(x)
    for attempt in range(80):
        e=Emit();b=Banks(e,H,seed+attempt,static=True)
        b.fill(K-len(needed),[])
        for x in needed:
            if b.S.reduce(x)[0]:
                pair=b.seek(goal=x,trials=1024)
                if pair is None:break
                b.create(pair,'locked_bias')
        if any(b.S.reduce(x)[0] for x in needed):continue
        b.fill(K,[])
        stencil=(1<<K)-1
        prefix=Lin((x&stencil,1<<q) for q,x in b.live.items())
        if len(prefix)==K:break
    else:raise RuntimeError('interpolation')
    assert K-8+len(coords)-4<=82
    w,stack=wires(e,by_degree(i for i in coords if i.bit_count()>1))
    result=[[r[0]]+[0]*15 for r in t];trials=[]
    for i,(r,o) in enumerate(g):
        h=[b.val(prefix.solve(r[j]&stencil)) for j in coords]
        for j,y in zip(coords,h):
            for lane in each(o):result[lane][j]^=y
        V,L,low,c=absorb(b,h,pivot[i],coords,seed*43+i);trials.append(c)
        bias=pivot[i]
        for j in range(0,len(V),2):
            a,c=V[j:j+2]
            U=b.S.solve(a)^dot(L[j+1],w)
            W=b.S.solve(c)^dot(L[j],w)
            e.gate(U,W,o<<11,'writes')
            bias^=a&c
        e.lin(b.S.solve(bias)^dot(low,w),o)
    close(e,stack)
    b.finish(high)
    delta=decode(result,H)[:A]
    assert np.array_equal(ref[::16],delta[::16])
    if k==10 and coords==M12:assert np.array_equal(delta[:16*K],ref[:16*K])
    stats=dict(active=len(g),low=coords,cache_dimension=K,bias_rank=len(needed),
      bits_changed=sum(int(x).bit_count() for x in (ref^delta).flat),
      unchanged_original_rows=int((~(ref[:1473]^delta[:1473]).any(axis=1)).sum()),
      unchanged_original_words=int(np.sum(ref[:1473]==delta[:1473])),
      unchanged_anchors=int(np.sum(~(ref[::16]^delta[::16]).any(axis=1))),
      attempts=attempt+1,completion_trials=trials,refills=b.misses)
    return e,stats,prev,prev^delta

def run_codesign():
    log='structured.jsonl'
    done={json.loads(x)['name'] for x in Path(log).read_text().splitlines()} if Path(log).exists() else set()
    for A in [1501,1588]:
        for k,c,K in [(10,M12,79),(10,M12,82),(10,M12,69),(10,M10,84),(1,M12,82),(1,M12,79)]:
            name=f'm16_{A}_B{k}_L{len(c)}_K{K}'
            if name in done:continue
            e,m,p,n=design(A,k,c,K)
            with open('circuits/'+name+'.npz','wb') as f:np.savez(f,prev=p,nxt=n)
            def designed(_):return e,m
            run(name,designed,p,n,'N1final periodic extension + M16 projection',log)
if __name__=='__main__':run_codesign()



