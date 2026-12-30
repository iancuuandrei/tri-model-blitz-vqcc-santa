# SPDX-License-Identifier: Apache-2.0
"""A complete word reference from the 70 input moments to a monic locator and the
unweighted Chien polynomial. No weight, root, #76 word or reference numerator enters decode().
Variable degrees and scratch in this file are classical. Never charge this as a circuit."""
from core import *
def psum(values):return np.bitwise_xor.reduce(values,axis=0)
def seq(xs,es):
    a=es.copy()
    s=np.empty((70,xs.shape[1]),np.int32)
    for j in range(70):
        a=mul(a,xs)
        s[j]=psum(a)
    return s
def draw():
    seed=old['VERIFIED']['local_sample']['seed']
    rng=np.random.default_rng(seed)
    hist=np.bincount(rng.choice(36,size=102400,p=p.weights()),minlength=36)
    parts=[]
    for t,count in enumerate(hist):
        for i in range(0,int(count),4096):
            n=min(4096,int(count)-i)
            # Same generator as C1, sampling only. Do not feed the generated locator to decode.
            _,_,x,e=p.word_sample(t,n,rng)
            if not i:
                y=seq(x[:,:1],e[:,:1])
                assert y[:,0].tolist()==M.syndromes(dict(zip(map(int,x[:,0]),map(int,e[:,0]))))[1:]
            parts.append(seq(x,e).T.astype(np.uint16))
    parts.append(np.array([c['shifted'] for c in history()],np.uint16))
    out=np.vstack(parts)
    assert out.shape==(102414,70)
    return out
def special():
    # Force first partial quotient of degree d at weight k via N=X^(k-d).
    groups=[];design=[]
    for k in range(1,36):
        roots=list(range(1,k+1))
        x=np.array(roots,dtype=np.int32)[:,None]
        derv=[1]*k
        for i in range(k):
            for j in range(k):
                if i!=j:derv[i]=M.mul(derv[i],roots[i]^roots[j])
        e=mul(I[np.array(derv,np.int32)[:,None]],I[x])
        # columns d=k,k-1,...,1 ; x*e=x^(k-d)/D'(x)
        ex=np.column_stack([np.array([M.EXP[M.LOG[z]*j%4095] for z in roots],np.int32) for j in range(k)])
        es=mul(e,ex);xs=np.broadcast_to(x,es.shape)
        block=seq(xs,es)
        assert np.all(np.argmax(block!=0,axis=0)==np.arange(k-1,-1,-1))
        groups.append((xs,es,block));design.extend([[k,d] for d in range(k,0,-1)])
    return groups
def divide_one(x,y):
    # Both vectors are trimmed to their exact degrees, same for all batch columns.
    m=len(y)-1
    assert y[-1].all() and len(x)>m
    w=x.copy()
    for i in range(len(x)-1,m-1,-1):
        w[i]=mul(w[i],I[y[-1]])
        if m:w[i-m:i]^=mul(w[i],y[:-1])
    return w[m:],w[:m]
def locator(series):
    """Use only the moments. For the word test bucket columns with equal public array sizes.
    Return the actual weight as inferred by the Euclidean degree and a bitmap of normal cuts."""
    n=series.shape[1]
    aa=np.zeros((71,n),np.int32);aa[-1]=1
    B=series[::-1].copy()
    outs=np.zeros((36,n),np.int32)
    lengths=np.zeros(n,np.int32)
    cuts=np.zeros((36,n),bool);cuts[0]=True
    jumps=collections.Counter()
    def descend(a,b,dp,d,ids):
        degs=degree(b)
        fin=degs<35
        if fin.any():
            sel=ids[fin];k=len(d)-1
            shape=poly(p.pad(k))
            outs[:,sel]=prod(shape,mul(d[:,fin],I[d[-1,fin]]))
            lengths[sel]=k
        for deg in np.unique(degs[~fin]):
            ix=degs==deg
            s=slice(None) if ix.all() else ix
            y=b[:int(deg)+1,s];q,c=divide_one(a[:,s],y)
            D=plus(dp[:,s],prod(d[:,s],q))
            k=len(D)-1;assert k<=35 and D[-1].all()
            cuts[k,ids[s]]=True;jumps[len(q)-1]+=int(ix.sum())
            descend(y,c,d[:,s],D,ids[s])
    descend(aa,B,np.zeros((1,n),np.int32),np.ones((1,n),np.int32),np.arange(n))
    assert np.all(outs[35]==1)
    return outs,lengths,cuts,jumps
def direct(D,low):
    """Solve T k = mu by a continued-fraction orthogonal basis. T is never assembled.
    F(t)=L'(t)/L(t); L is D with coefficient square roots, mu=coefficient sqrt(low).
    Each block has dimension deg(q), even except for the first singleton.
    """
    assert low.shape==(35,D.shape[1])
    mu=S[low]
    w=np.zeros_like(mu)
    L=S[D]
    jumps=collections.Counter()
    single=np.zeros(D.shape[1],bool)
    def advance(a,b,prev,basis,ids):
        for m0 in np.unique(m0s:=degree(b)):
            m=int(m0);assert m>=0,'non-squarefree padding'
            ix=m0s==m
            s=slice(None) if ix.all() else ix
            sub=ids[s]
            y=b[:m+1,s];q,c=divide_one(a[:,s],y)
            d=len(q)-1
            assert d==len(a)-1-m
            u=basis[:,s];v=prev[:,s]
            jumps[d]+=len(sub)
            if len(u)==1:assert d==1 and (q[1]==1).all()
            else:
                assert d%2==0 and not q[1::2].any()
                if d>2:single[sub]=True
            # t^h P_i tests against input moments.
            H=np.array([psum(mul(u,mu[j:j+len(u),sub])) for j in range(d)])
            z=np.array([psum(mul(H[:d-j],q[j+1:])) for j in range(d)])
            ans=prod(z,u)
            w[:len(ans),sub]^=ans
            new=plus(v,prod(q,u))
            if m:advance(y,c,u,new,sub)
            else:
                assert len(new)==36 and np.array_equal(mul(new,y[0]),L[:,sub])
    n=D.shape[1]
    advance(L,lift(L[1::2]),np.zeros((1,n),np.int32),np.ones((1,n),np.int32),np.arange(n))
    return sq(w),jumps,single
def decode(series):
    D,t,cuts,steps=locator(series)
    K,trace,zero=direct(D,series[:35])
    return D,K,t,cuts,steps,trace,zero
def rem(a,b):return stress.divide(a,b)[1]
def rewind(D,K):
    """Compute all 70 original moments from the compact final state, not the roots."""
    A=rem(prod(lift(D[1::2]),K),D)
    wide=np.zeros((105,D.shape[1]),np.int32);wide[-35:]=A
    return stress.divide(wide,D)[0][::-1],A
def tally(seq0):
    return {str(k):int(v) for k,v in sorted(seq0.items())}
def run():
    fast='--fast' in sys.argv
    arr=draw()
    if not fast:
        path=ROOT/'tmp'/'S.npy'
        if path.exists():assert np.array_equal(np.load(path,allow_pickle=False,mmap_mode='r'),arr)
        else:np.save(path,arr,allow_pickle=False)
    if fast:arr=np.vstack([arr[::101][:1000],arr[-14:]])
    ref=data();assert len(arr)==len(ref)
    n=len(arr)-14
    tables=[]
    for _ in range(2):
        tables.append({k:collections.Counter() for k in ('weights','steps','trace','non_normal','counts','joint')})
    hK=hashlib.sha256();hDN=hashlib.sha256();hDK=hashlib.sha256();first={}
    U=poly(p.v.U);prod76=prod(U,lift(sq(K76())))
    for pos,b in batches(arr,2048):
        s=b.T.astype(np.int32)
        d,k,t,normal,steps,trace,j=decode(s)
        recovered,N=rewind(d,k)
        assert np.array_equal(recovered,s)
        # All 71 outputs compared to the two independent archived-scale input polynomials.
        exp=ref[pos:pos+len(b)].T.astype(np.int32)
        assert np.array_equal(mul(d,exp[35]),exp[:36])
        assert np.array_equal(mul(rem(prod(U,N),d),exp[35]),exp[36:])
        scan76=rem(prod(prod76,k),d)
        hK.update(scan76.T.astype(np.uint16).tobytes())
        hDN.update(np.vstack((d[0:35],N)).T.astype(np.uint16).tobytes())
        hDK.update(np.vstack((d[0:35],k)).T.astype(np.uint16).tobytes())
        rec=tables[int(pos>=n)]
        rec['weights'].update(t.tolist());rec['steps'].update(steps);rec['trace'].update(trace)
        unbalanced=(np.arange(36)[:,None]<=t)&~normal
        for i,v in enumerate(unbalanced):
            if v.any():rec['non_normal'][i]+=pop(v)
        off=unbalanced.any(axis=0)
        rec['joint'].update((int(a)*2+int(bb)) for a,bb in zip(off,j,strict=True))
        for name,val in [('any_locator_jump',off),('miss_at_18',unbalanced[18]),('exhausted_before_18',t<18),
                         ('any_trace_jump',j),('both',off&j),('no_jump',~off&~j),('exact_k35',t==35)]:
            rec['counts'][name]+=pop(val)
            if val.any() and name not in first:
                ii=int(np.flatnonzero(val)[0])
                first[name]=dict(index=pos+ii,weight=int(t[ii]),missing=np.flatnonzero(unbalanced[:,ii]).tolist(),s=s[:,ii].tolist())
        if pos==0 or pos>=n:print('VERIFIED S to DK',pos+len(b),tables[0]['counts'],flush=True)
    if not fast:
        assert hK.hexdigest()==old['VERIFIED']['local_sample']['S3_output_sha256']
        assert np.array_equal(np.bincount([e['weight'] for e in history()],minlength=36),[tables[1]['weights'][i] for i in range(36)])
        assert np.array_equal(read(C1/'receipts'/'fixtures.json')['VERIFIED']['weight_hist'],[tables[0]['weights'][i] for i in range(36)])
    q=np.zeros((70,1),np.int32)
    d,k,t,*_=decode(q);assert t[0]==0 and not k.any() and not rewind(d,k)[0].any()
    extra=1
    for xs,es,s in special():
        d,k,t,cuts,*_=decode(s)
        assert np.all(t==len(xs))
        assert np.all(1+np.argmax(cuts[1:],axis=0)==np.arange(len(xs),0,-1))
        assert np.array_equal(rewind(d,k)[0],s)
        def peval(f):
            acc=np.zeros_like(xs)
            for x in f[::-1]:acc=mul(acc,xs)^x
            return acc
        assert not peval(d).any() and np.array_equal(peval(k),mul(xs,es))
        extra+=s.shape[1]
    print('VERIFIED converted to #76 output',hK.hexdigest(),'directed',extra,flush=True)
    store('direct',dict(VERIFIED=dict(scope="Complete classical S -> monic (D,Kraw) -> S, no externally supplied support or degree to decode. Independent public remap matched #76. No gate or quantum width claim.",
          weighted=n,historical=14,designed=extra,seed=old['VERIFIED']['local_sample']['seed'],raw_70_moments_sha256=sha(arr),
          monic_D_N_sha256=hDN.hexdigest(),monic_D_K_sha256=hDK.hexdigest(),restored_K76_sha256=hK.hexdigest(),zero_word_failures=0,
          cohorts=[{k:tally(x) for k,x in row.items()} for row in tables],first_examples=first),
        PROJECTED=dict(build=False,global_Q=None,charged_T=None,net_saving=None)))
if __name__=='__main__':run()
