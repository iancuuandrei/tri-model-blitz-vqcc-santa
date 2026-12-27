"""Materialize x from a 36-wire abstract physical code, no division.
The code includes one bit of tapered residual to disambiguate small x.
This is a materializer, NOT the in-place inverse of an irreversible function."""
from factor import *
from itertools import combinations
def affine(seq,mask):
    y=0
    while mask:
        m=mask&-mask;mask-=m
        y^=seq[m.bit_length()-1]
    return y
def vec(xs):
    return int.from_bytes(np.packbits(xs,bitorder='little'),'little')
def quad(g,w,cols,goal):
    # Gaussian elimination over the 255-element small branch. Free affine
    # part first. Factor the alternating matrix into rank-two terms.
    n=len(w)
    pairs=[(i,j) for j in range(n) for i in range(j)]
    basis={}
    for i,r in enumerate(cols+[cols[a]&cols[b] for a,b in pairs]):
        k=1<<i
        while r:
            p=r&-r
            if p not in basis:basis[p]=r,k;break
            u,t=basis[p];r^=u;k^=t
    v=goal;co=0
    while v:
        p=v&-v
        if p not in basis:raise ValueError(('insufficient quadratic span',len(basis)))
        a,b=basis[p];co^=b;v^=a
    adj=[0]*n
    for j,(a,b) in enumerate(pairs):
        if co>>(n+j)&1:adj[a]^=1<<b;adj[b]^=1<<a
    linear=co&((1<<n)-1);z=0;products=[]
    while any(adj):
        i=next(i for i,t in enumerate(adj) if t)
        j=(adj[i]&-adj[i]).bit_length()-1
        a,b=adj[i],adj[j]
        linear^=a&b
        z^=g.prod(affine(w,a),affine(w,b))
        products.append((a,b))
        for t in range(n):
            if a>>t&1:adj[t]^=b
            if b>>t&1:adj[t]^=a
    assert goal==__import__('functools').reduce(int.__xor__,[affine(cols,a)&affine(cols,b) for a,b in products],affine(cols,linear))
    return z^affine(w,linear),dict(span=len(basis),rank=2*len(products),linear=linear,products=products)
def synth():
    g=Graph(36)
    sel=load(HERE/'factor.json')['selected']
    assert sel==[27,18,10,32]
    old,tmp=compiler(*sel)
    # Specialize Y[25]=1, Y[26]=0 so no qubits for constants.
    args=[1]+g.ins[:32]+[1,0]+g.ins[32:35]
    for a,b in old.gates:args.append(g.prod(affine(args,a),affine(args,b)))
    base=[affine(args,t) for t in tmp]
    d=g.ins[:7];sat=g.ins[32:35]
    f=g.prod(g.prod(sat[0],sat[1]),sat[2])
    e=g.prod(f,base[0]);a,b=d[2],d[5]
    ea,eb=g.prod(e,a),g.prod(e,b);eab=g.prod(ea,b)
    n=base[:]
    for q,r in zip([eab,e^ea^eb^eab,ea^eab,eb^eab],[4194301^(1<<20),1527887^(2<<20),1600561^(3<<20),1864135^(1<<20)]):
        for j,t in enumerate(const(r,22)):
            if t:n[j]^=q
    data={'n_only':g.budget(n,22)}
    xs=np.arange(1,256);kr,ds,P,D,u,ys,rs=cr(xs)
    v=pack(ds>>1,7);y=pack(ys,25)
    features=[1,g.ins[-1]]+g.ins[7:32]+g.ins[:7]+n[:]
    truth=[(1<<255)-1,vec((rs>>1)&1)]+y+v+pack(norm(xs)[0],22)
    # No true k bit is input. Output changes on the saturated branch.
    # x<=3 identified by the patched-input predicate except x4.
    p=[]
    for threshold in (63,15):
        t,log=quad(g,features,truth,vec(xs<=threshold))
        data[str(threshold)]=log;p.append(g.prod(f,t))
    p.append(e^eb^eab)
    k=[sat[0]^p[0]^p[1]^p[2],sat[1]^p[0]^p[2],sat[2]^p[0],p[0]]
    data['n_and_k']=g.budget(n+k,26)
    a=n[:]
    for i,b in enumerate(k):
        a=g.mux(b,ext(a[2<<i:],22),a)
    data['full']=g.budget(a,22)
    print({t:data[t] for t in ['n_only','n_and_k','full']},flush=True)
    return g,a,data
if __name__=='__main__':
    g,a,log=synth()
    for x in chunks(65536):
        kr,d,P,D,u,y,v=cr(x)
        assert np.all(y>>25==1)
        replay(g,[(d>>1,7),(y,25),(np.minimum(kr,7),3),(v>>1,1)],a,x)
    log.update(replay=N,mismatch=0,sign_failures=0)
    dump('backward',log,[HERE/'factor.py',HERE/'factor.json',HERE/'xag.py',HERE/'inverse.py'])
