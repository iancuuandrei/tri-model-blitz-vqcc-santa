# SPDX-License-Identifier: Apache-2.0
"""Independent, batched #76 S1 and S2 word replay on the matched weighted cohort.
Compare the estimator built from error positions with the actual public factor order.
No circuit-level verification. See source76/NOTICE and dqi_v8/v8_model.py.
"""
from pathlib import Path
import os,sys,json,collections
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(Path(__file__).resolve().parent))
import projective as p
from projective import np,M,v,I,E,L,S,mul,XU,word_sample,HERE,ROOT
def sq(x):return mul(x,x)
def sumw(x):return np.bitwise_xor.reduce(x,axis=0)
def km(u,v):
    a,b=u;c,d=v;x=mul(a,c)
    return np.array([x^mul(2048,mul(b,d)),x^mul(a^b,c^d)])
def ks(u):return np.array([sq(u[0])^mul(2048,sq(u[1])),sq(u[1])])
def kr(u):return np.array([S[u[0]^mul(2048,u[1])],S[u[1]]])
def ki(u):
    a,b=u
    return mul(np.array([a^b,b]),I[mul(a,a^b)^mul(2048,sq(b))])
def view(x,j):return np.array([x[0]^mul(x[1],M.t_of(j)),x[1]])
def product_lin(x,y):return np.array([mul(x[0],y[0]),mul(x[0],y[1])^mul(x[1],y[0]),mul(x[1],y[1])])
F=np.arange(4096,dtype=np.int32)
def yf(a):
    t=F^M.t_of(a)
    k=I[mul(t,t^1)^2048]
    r=mul(XU,k);s=mul(r,k)
    return np.array([mul(r,t^1),r,mul(s,sq(t^1)^2048),s])
geo=[yf(j) for j in range(17)]
def S1(xs,es,tape=None):
    m=xs.shape[1];one=np.ones(m,dtype=np.int32)
    Y=[]
    for a in range(17):
        x=geo[a]
        Y.append(np.array([sumw(mul(row[xs],es)) for row in x]).reshape(2,2,m))
    w=mul(es,XU[xs]); z=mul(w,I[xs])
    head0=Y[0][0]
    assert head0.any(axis=0).all()
    heads=[view(ki(head0),0)]
    # For evaluating the two projective ratios a common nonzero incoming carry
    # cancels. Its phases and uncomputation are outside this word-level check.
    for a in range(1,17):
        k0=M.kappa(a)^M.kappa(0)
        n,dy=Y[a]
        e=mul(kr(dy),S[k0])^kr(n)
        d=np.array([one,one^1])
        for j,h in enumerate(heads):
            a0=(j+1)//2
            k=M.kappa(a)^M.kappa(a0)
            hv=view(h,a)
            if j%2:e^=mul(S[h[1]],n)
            else:
                g=S[M.t_of(a)^k^2048]
                hvbar=np.array([S[h[0]]^mul(g,S[h[1]]),S[h[1]]])
                e=mul(e^km(hvbar,n),I[k])
            n,d=mul(d^km(hv,n),I[k]),n
        flip=~n.any(axis=0)
        if 2*a-1<17:assert not flip.any()
        n,d=np.where(flip,d,n),np.where(flip,n,d)
        assert n.any(axis=0).all()
        if tape is not None:tape.append((n,flip))
        nin=ki(n)
        pa=view(km(d,nin),a)
        y=km(e,nin);y[0]^=S[pa[1]]
        pb=view(ks(ki(y)),a)
        heads.extend([pa,pb])
    assert len(heads)==33
    return heads,(sumw(z),one,sumw(mul(z,I[xs]))),(sumw(w),one,sumw(mul(w,xs)))
def traverse(heads,state,inf):
    n,d,w=state
    for j,h in enumerate(heads):
        u,v=h[::-1] if inf else h
        f=1 if inf else I[M.kappa((j+1)//2)]
        a=mul(d^mul(u,n),f)
        n,d,w=a,n,mul(w^mul(v,sq(n))^mul(a,n),f)
    return np.array([n,d,w])
def finish(heads,A,B):
    a=traverse(heads,A,False)
    b=traverse(heads,B,True)
    sw=a[0]==0
    u,vv,w=np.where(sw,b,a)
    n,d,e=np.where(sw,a,b)
    h=u==0
    x=mul(vv,I[u]);y=mul(w,sq(I[u]))
    f=np.array([np.where(sw,y,x),np.where(sw,x,y)])
    n1=d^mul(y,n);w1=e^mul(x,sq(n))
    C=n1==0
    xx=mul(n,I[n1]);yy=mul(w1,sq(I[n1]))
    N=np.array([np.where(C,0,np.where(sw,xx,yy)),np.where(C,1,np.where(sw,yy,xx))])
    D=product_lin(f,N)
    D[0]^=(sw&~C).astype(np.int32)
    D[2]^=(~sw&~C).astype(np.int32)
    D[1]^=h.astype(np.int32);D[2]^=h.astype(np.int32)*2048
    # A nonzero escrow here would require the physical specialized branch.
    assert not (h & ~heads[18].any(axis=0) & heads[17].any(axis=0)).any()
    for j in reversed(range(33)):
        q=M.kappa((j+1)//2)
        U=np.zeros((len(N)+2,len(x)),dtype=np.int32)
        U[:len(N)]^=mul(q,N);U[1:-1]^=N;U[2:]^=N
        U^=p.pencil(D,heads[j])
        N,D=D,U
    assert D[-1].all()
    return mul(D,I[D[-1]]),mul(N,I[D[-1]])
def main():
    seed=0x76D310;n=102400
    rng=np.random.default_rng(seed)
    hist=np.bincount(rng.choice(36,size=n,p=p.weights()),minlength=36)
    assert not hist[:18].any()
    ct=collections.Counter()
    for t,count in enumerate(hist):
        for start in range(0,int(count),4096):
            batch=min(4096,int(count)-start)
            D,N,xs,es=word_sample(t,batch,rng)
            H,A,B=S1(xs,es)
            D2,N2=finish(H,A,B)
            assert np.array_equal(D2,D) and np.array_equal(N2,N),(t,int((D2!=D).sum()),int((N2!=N).sum()))
            err=dict(zip(map(int,xs[:,0]),map(int,es[:,0])))
            _,Y,g,f=v.data8(M.syndromes(err))
            ref=v.extractor_old(Y)[0]
            assert all(tuple(x[:,0])==tuple(y) for x,y in zip(H,ref,strict=True))
            assert g==(A[0][0],A[2][0]) and f==(B[0][0],B[2][0])
            ct['scalar_S1_crosschecks']+=1
            ct['matches']+=batch
    assert ct['matches']==n
    original=ROOT/'source76/stack/fixed_input/runs/20261117T214100Z-dqi-direct-bezout/physical_locators.dat'
    old={int(t):list(map(int,pad)) for t,vv,*pad in (s.split() for s in original.read_text().splitlines())}
    changed=[t for t in old if old[t]!=p.pad(t)]
    assert changed==list(range(19,33))
    output=dict(VERIFIED=dict(scope="S1 geometric evaluations, normalized extraction, scalar jets, terminal, S2 forward against padded input pairs",
             seed=seed,mismatched_legacy_padding_weights=changed,counts=dict(ct),unequal_pairs=0,
             limitations="Homogeneous comparison after monic normalization. Same inputs as projective and stress. No inner gate or HMR claim."))
    print(output)
    (HERE/'front.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=="__main__":main()
