# SPDX-License-Identifier: Apache-2.0
"""Numerical calibration and synthesis of three-point product spaces.

The optional export command is the only reader of Jake D'Amico's Apache text
data. It reduces two spans to canonical row echelon form. The only other
calibration is a 77-bit high projection to seed the rank-zero equation.
Production synthesis reads the two spaces and seed, no operand pairs.
"""
from geometry import *
from itertools import combinations
B76=(1<<76)-1
def deviation(x,p):
    return (on(x,p)^on(x,0)^(-(((x>>p)^x)&1)))&B76
def principal(v):return bank(v)^(-int(v&1)&((1<<77)-1))
def decode(row):return [ALL]+axes(row)
def markers(V):
    return [p for p in range(1,16) if any(deviation(x,p) for x in V)]
def export(root):
    data={}
    for k in CODED:
        path=Path(root)/f'angle_k_{k}.plan'
        U,P=read(path)
        V=canonical([*ADDR,*[mon(m) for m in range(1,16)],*[a&b for a,b in U]])
        S=canonical([*V,*[a&b for a,b in P]])
        pts=markers(V); domain=ALL^sum(delta(p) for p in pts)
        cache=span([ALL&domain]+[x&domain for x in V])
        anchors=[]
        for a,b in P:
            if all(not deviation(x,i) and not ((x^(x>>i))&1) for i in set(range(1,16))-set(pts) for x in (a,b)):
                if solve(cache,(a&b)&domain)==None:
                    anchors.append(min(principal(a),principal(b)))
        assert len(anchors)==1
        data[k]=dict(donor_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     cache=list(map(hex,V)),augmented=list(map(hex,S)),anchor=hex(anchors[0]))
    Path('spaces.json').write_text(json.dumps(data,indent=1)+'\n')
def restrict(V,F):
    return [mul(v,V) for v in kernel([F(x) for x in V])]
def allsum(B):
    t=[0]
    for b in B:t.extend(x^b for x in t.copy())
    return t
def reduce0(Q,x):
    r=0
    while x:
        i=x.bit_length()-1
        if i in Q:x^=Q[i][0]
        else:r|=1<<i;x^=1<<i
    return r
def project(V,w):return [x for x in V if solve(w,x)==None]
def stagea(V,pts):
    high=canonical(restrict(V,lambda x:x^lift(bank(x))))
    pure=[ALL]+high+[delta(i) for i in range(1,16)]
    S=span(pure)
    only={p:restrict(V,lambda x:x&~delta(p)) for p in pts}
    points=[]
    for p in pts:
        D=canonical([x^(delta(p) if (x>>p)&1 else 0) for x in only[p]])
        for x in D:
            assert add(S,x,0)==None
            points.append(x)
    assert len(points)==8
    # A two-point feature has the form (X+e_p)(Y+e_q). Reading its
    # two deviations recovers the *opposite* high part modulo constants.
    hb=[bank(x) for x in high]
    U=span([x&B76 for x in hb]);assert len(U)==len(hb)
    D=[x for x in V if solve(S,x)==None]
    pairs=[]
    for p,q in combinations(pts,2):
        def restrict2(x):
            z=reduce0(U,deviation(x,p)) | (reduce0(U,deviation(x,q))<<76)
            for i in pts:
                if i not in (p,q):z=(z<<76)|deviation(x,i)
            return z
        Y=restrict(V,restrict2)
        A=span(pure+points);valid=[]
        for w in Y:
            if add(A,w,0)==None:valid.append(w)
        print('merge candidates',p,q,len(valid),flush=True)
        if not valid:continue
        X=[mul(solve(U,deviation(x,q)),hb) for x in valid]
        Y=[mul(solve(U,deviation(x,p)),hb) for x in valid]
        B=[bank(x)^((1<<77)-1 if x&1 else 0) for x in valid]
        R=span(hb);pr=0;u=v=t=0
        for n in range(1,1<<len(valid)):
            j=(n&-n).bit_length()-1
            u^=X[j];v^=Y[j];t^=B[j]
            if solve(R,t^(u&v)) is None:continue
            a=lift(u)^delta(p);b=lift(v)^delta(q)
            if add(S,a&b,0)==None:pairs.append((a,b))
    assert len(S)==99 and all(solve(S,x)!=None for x in V),(len(S),len(pairs))
    return dict(high=list(map(hex,hb)),merged=[[hex(x),hex(y)] for x,y in pairs],points=list(map(hex,points)))
def mixrow(x,off):
    return sum(deviation(x,p)<<(i*76) for i,p in enumerate(off))
def mrank(z):
    S={}
    while z:
        add(S,z&B76,0)
        if len(S)>2:return 3
        z>>=76
    return len(S)
def decompose(m):
    S={}
    basis=[];xs=[0,0]
    for j in range(12):
        v=(m>>(j*76))&B76
        w=solve(S,v)
        if w is None:
            w=1<<len(S);add(S,v,w);basis.append(v)
        for t in bits(w):xs[t]|=1<<j
    return basis,xs
def projected_terms(S,off,k):
    # A rank-two term vanishes under a random contraction with probability
    # 1/4. Intersect three contractions to isolate very small subspaces.
    # Enumerate their span and keep only candidates with exact rank <= 2.
    rng=Random(550009+177*k)
    B=canonical_plain([mixrow(x,off) for x in S]);b=len(B)
    cols=[[(x>>(76*j))&B76 for j in range(12)] for x in B]
    basis={};out=set()
    for trial in range(3000):
        masks=[rng.randrange(1,4096) for i in range(3)]
        val=[sum(mul(y,v)<<(76*j) for j,y in enumerate(masks)) for v in cols]
        K=kernel(val)
        if len(K)>10:continue
        for w in allsum([mul(a,B) for a in K]):
            if not w or w in out or mrank(w)>2:continue
            out.add(w);add(basis,w,0)
        if len(basis)==b:break
    print('span',k,'dimension',b,'terms',len(out),'rounds',trial+1,flush=True)
    assert len(basis)==b
    return sorted(out,key=lambda a:(mrank(a),a)),b
def canonical_plain(V):
    S=span(V);L=[];piv=[]
    for i in sorted(S):
        x=S[i][0]
        for j,y in zip(piv,L):
            if (x>>j)&1:x^=y
        piv.append(i);L.append(x)
    return L

if __name__=='__main__':
    if sys.argv[1]=='export':export(sys.argv[2])
    else:
        data=json.load(open('spaces.json'))
        for k in map(int,sys.argv[1:]):
            t=data[str(k)];V=decode(t['cache']);pts=markers(V)
            h=stagea(V,pts);print(k,len(h['high']),len(h['points']),len(h['merged']))
            assert len(pts)==3
            terms,r=projected_terms(decode(t['augmented']),[x for x in range(1,16) if x not in pts],k)
