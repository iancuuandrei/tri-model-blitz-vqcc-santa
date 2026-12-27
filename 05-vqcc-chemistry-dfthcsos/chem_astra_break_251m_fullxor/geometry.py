# SPDX-License-Identifier: Apache-2.0
"""Synthesize a low, high, mixed and point basis and fit output coordinates."""
from tensor import *
from ctypes import *
from itertools import combinations
def shear(H,sub,rng):
    # Find (u*v) in requested span but independent of previous products.
    S={};d=len(H)
    for x in H:add(S,x,0)
    n=0
    for v in sub:
        if add(S,v,1<<n) is None:n+=1
    r=0
    for i in range(77):
        if add(S,1<<i,1<<(n+r)) is None:r+=1
    M=(c_uint64*(d*d*3))()
    for i in range(1,d):
        for j in range(1,i):
            x=solve(S,H[i]&H[j])
            x=(x>>n)^((x&((1<<n)-1))<<r)
            for k in (3*(d*i+j),3*(d*j+i)):
                M[k]=x&((1<<64)-1); M[k+1]=x>>64
    lib=CDLL(str(Path('cuts.so' if os.name!='nt' else 'cuts.dll').resolve()))
    fn=lib.cut;fn.argtypes=[c_int,c_int,POINTER(c_uint64),c_uint64,c_int,POINTER(c_uint64)]
    out=(c_uint64*4)()
    v=fn(d,r,M,rng.getrandbits(63),1<<min(22,d-1),out)
    if v<0:raise ValueError(('no next direction',d,r))
    a=mul(out[0],H); b=mul(out[2],H)
    assert 0<solve(S,a&b)<(1<<n)
    return lift(a),lift(b)
def axes(pair):
    return [int(x,16) for x in pair]
def key_point(x):
    v=0
    while x:v|=x&65535;x>>=16
    assert v.bit_count()==1
    return v.bit_length()-1
def on(x,p):
    return bank((x>>p)&ALL)
def delta(p):return (ALL//65535)*0+sum(1<<j for j in range(p,A,16))
def point_vec(x,p):return lift(x)&delta(p)
def generate(k,donor,seed=1088):
    rng=Random(seed+317*k); hi=axes(donor['high'])
    gates=[]; V=[ALL,*ADDR]
    def push(x,y):
        assert solve(span(V),x)!=None and solve(span(V),y)!=None
        assert solve(span(V),x&y)==None
        gates.append((x,y)); V.append(x&y)
    # Construct delta-compatible low basis using a shuffled parity tree.
    for t in (2,3,4):
        masks=[i for i in range(1,16) if i.bit_count()==t]
        rng.shuffle(masks)
        for mask in masks:
            bit=1<<rng.choice(list(bits(mask)))
            push(mon(bit),mon(mask^bit))
    Hb=[bank(x) for x in [ALL,*ADDR[4:]]]
    while len(Hb)<=len(hi):
        a,b=shear(Hb,hi,rng);push(a,b); Hb.append(bank(a&b))
    for a,b in map(axes,donor['merged']):
        push(a,b)
    # Reconstruct the point labels from the restriction to their own column.
    assert len(V)==91
    points=sorted(axes(donor['points']),key=lambda x:(key_point(x),x))
    for g in points:
        p=key_point(g)
        S=span([on(x,p) for x in V[:91]])
        coord=solve(S,on(g,p));assert coord is not None
        push(delta(p),mul(coord,V))
    assert len(V)==99
    P=[tuple(axes(x)) for x in donor['planes']]
    W=np.load('inherited/guarded.npz')['angle_words']
    T=targets(W,k); H=span(V)
    # Fit products and linear outputs afresh on the exact local delta.
    S=span(V+[x&y for x,y in P])
    for column in T:
        if solve(S,column) is None:
            options=[]
            for p in sorted(set(map(key_point,points))):
                R=span(V+[x&y for x,y in P]+[1<<i for i in range(p,A,16)])
                z=solve(R,column)
                if z!=None:
                    f=z>>(len(V)+len(P))
                    c=solve(span([on(v,p) for v in V[:91]]),f)
                    if c is not None:options.append((f.bit_count(),p,c))
            _,p,c=min(options);P.append((delta(p),mul(c,V)))
            S=span(V+[x&y for x,y in P])
    F=[solve(S,x) for x in T]
    assert None not in F
    fans=[sum(((x>>i)&1)<<j for j,x in enumerate(F)) for i in range(len(V)+len(P))]
    # Fold all equal-fan corrections on a single point before scheduling.
    group={}
    for i,(u,v) in enumerate(P):
        val=u&v; dest=fans[len(V)+i]
        j=key_point(val) if val and val&~delta(next(bits(val))%16)==0 else None
        if not dest or j is None:continue
        if (j,dest) not in group:group[j,dest]=i;continue
        h=group[j,dest];a,b=P[h]
        c=solve(span([on(w,j) for w in V[:91]]),on(val^(a&b),j))
        assert c is not None
        P[h]=(delta(j),mul(c,V))
        fans[len(V)+i]=0
    # Remove rank-deficient or unused planes.
    pairs=[(u,v) for i,(u,v) in enumerate(P) if fans[len(V)+i]]
    return dict(k=k,gates=gates,V=V,pairs=pairs,points=list(map(key_point,points)))
if __name__=='__main__':
    data=json.load(open('tensor.json'))
    for k in CODED:
        T=generate(k,data[str(k)])
        print(k,'P',len(T['pairs']),'Q',T['points'],flush=True)
        Path(f'data{k}.json').write_text(json.dumps(T)+'\n')
