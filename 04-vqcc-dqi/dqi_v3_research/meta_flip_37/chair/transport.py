# SPDX-License-Identifier: Apache-2.0
"""Explicit input isomorphisms and physical output projections for the 166-product DQI charts."""
from pathlib import Path
import psutil, json, zipfile, sys, os, hashlib, collections
from functools import lru_cache
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
root=Path(__file__).resolve().parents[1]
lab=root.parent
src=lab/'source76'
seed68=lab.parent/'dqi_astra68_kernel_forge_aligned_depth2'
sys.path[:0]=[str(root),str(lab/'binary_divsteps_01'/'chair')]
import verify_and_benchmark as ref
import archive36 as b
from functools import reduce
from operator import xor
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
M=4095
W=(1<<24)-1
E=[1]
for i in range(4094):E.append(ref.mul(E[-1],2))
assert len(set(E))==4095 and ref.mul(E[-1],2)==1
L=[-1]*4096
for i,x in enumerate(E):L[x]=i
E=E+E
def m(x,y):return E[L[x]+L[y]] if x and y else 0
def inv(x):
    assert x
    return E[M-L[x]]
def rt(x):return E[(L[x]*2048)%M] if x else 0
def cj(x):return x^(x>>12)
def sc(x,s):return m(x&M,s)|(m(x>>12,s)<<12)
def mul(x,y):
    a=x&M;c=y&M;u=x>>12;v=y>>12
    uv=m(u,v)
    return (m(a,c)^m(2048,uv))|((m(a,v)^m(c,u)^uv)<<12)
def sqrt(x):
    return rt((x&M)^m(x>>12,2048))|(rt(x>>12)<<12)
def norm(x):return mul(x,cj(x))
def div(x,y):return sc(mul(x,cj(y)),inv(norm(y)))
def kap(a):return 2048^(2*a)^m(2*a,2*a)
def residual(t,z,n):return mul(mul(t,z)^cj(z),n)^cj(mul(z,n))
def coords(z,x,y):
    a,b,c,d=x&M,x>>12,y&M,y>>12
    det=inv(m(a,d)^m(b,c))
    return m(m(z&M,d)^m(z>>12,c),det)|(m(m(z&M,b)^m(z>>12,a),det)<<12)
@lru_cache(None)
def geom(t):
    # We solve the two singular lines of the 24-bit residual map independently.
    r=[]
    for z in [1,*range(4096,8192)]:
        h=mul(t,z)^cj(z)
        if norm(h)!=norm(z):continue
        n=1^div(cj(z),h)
        if not n:n=1
        assert not residual(t,z,n)
        r.append((z,n))
    assert len(r)==2,(t,r)
    (z0,n1),(z1,n0)=r
    A,B,C,D=[mul(mul(x,x),y)for x in(z0,z1) for y in(n0,n1)]
    k=div(C,B)
    assert 0<k<=4095
    i=inv(k)
    xcols=[coords(sqrt(1<<j),z0,z1)for j in range(24)]
    ncols=[coords(1<<j,n0,n1)for j in range(24)]
    ncols=[(n&~M)^m(k,n&M)for n in ncols]
    return (xcols,ncols,sc(residual(t,z0,n0),i),sc(A^C,i),residual(t,z1,n1),D^B,B,k)
def masks(rows):
    # 24 independent input directions in each of the two arguments.
    d={}
    for x in rows:
        while x:
            b=x.bit_length()-1
            if b not in d:d[b]=x;break
            x^=d[b]
    return len(d)
def act(cols,x):
    r=0
    while x:
        l=x&-x
        r^=cols[l.bit_length()-1];x^=l
    return r
def pull(cols,x):return sum(((c&x).bit_count()&1)<<j for j,c in enumerate(cols))
def base_terms(rank62,rank42):
    p=[(y,x,w) for x,y,w in rank62]
    q=[(y<<12,x<<12,w<<24)for x,y,w in rank62]
    s=[]
    squares=[m(1<<i,1<<i) for i in range(12)]
    for x,y,w in rank42:
        a=pull(squares,x)
        s.append((a^(a<<12),y^(y<<12),w<<48))
    return p+q+s
def canonical(x,n):
    a=x&M;b=x>>12;c=n&M;d=n>>12
    return m(c,a)^(m(c,m(a,a))<<12)^(m(b,d)<<24)^(m(m(b,b),d)<<36)^(m(m(a^b,a^b),c^d)<<48)
def table(terms):
    out=[0]*576
    for x,y,w in terms:
        assert 0<x<=W and 0<y<=W and w>0
        while x:
            a=x&-x;x^=a;l=24*(a.bit_length()-1)
            t=y
            while t:
                z=t&-t;t^=z
                out[l+z.bit_length()-1]^=w
    return out
def physical(a,j,kind,aa,jj,tu,tv):
    c=rt(kap(aa)^kap(jj))
    t=tu^(tv<<12)
    if kind=='B': t^=inv(c)
    else:c=1
    xcols,ncols,u,p,v,q,b,k=geom(t)
    wcols=[sc(sc(u,c),1<<j)<<24 for j in range(12)]+[sc(p,1<<j)for j in range(12)]+[sc(sc(v,c),1<<j)<<24 for j in range(12)]+[sc(q,1<<j)for j in range(12)]+[sc(b,1<<j)for j in range(12)]
    assert masks(xcols)==masks(ncols)==24 and masks(wcols)==48
    return xcols,ncols,wcols,t,c,k
def raw(a,j,kind,aa,jj,tu,tv):
    f=seed68/'aligned_terms'/f'{a}-{j}-{kind}.txt'
    terms=[tuple(map(int,l.split()))for l in f.read_text().splitlines()if l.strip()]
    assert len(terms)==166 and max(w for _,_,w in terms)<1<<48
    return table(terms),sha(f)
def compare(rows,tag,terms):
    out=[]
    for r in rows:
        x,n,w,t,c,k=physical(*r)
        lifted=[(pull(x,l),pull(n,j),act(w,v))for l,j,v in terms]
        aa=table([e for e in lifted if e[2]])
        direct=[mul(1<<i,1<<j)^(sc(residual(t,sqrt(1<<i),1<<j),c)<<24) for i in range(24)for j in range(24)]
        assert aa==direct,(r,t)
        digest=None
        if tag=='68':
            bb,digest=raw(*r)
            assert bb==aa,r
        out.append(dict(id=r,X=x,N=n,W=w,t=t,scale=c,k=k,source_sha256=digest,physical_terms=sum(bool(e[2])for e in lifted)))
    return out
def chart_lists():
    old=[(int(a),int(j),kind,int(aa),int(jj),int(u),int(v))for a,j,kind,aa,jj,u,v in
             (l.split() for l in (seed68/'charts.txt').read_text().splitlines()if l.strip())]
    assert len(old)==len(set(old))==180
    with zipfile.ZipFile(b.OLD/'evidence.zip')as z: pl=json.loads(z.read('isolated/stack/placement.json'))
    assert set(pl['aligned'])==set(range(7,17))
    assert sorted((a,j,k)for a,j,k,*_ in old)==sorted((a,j,k) for a in range(7,17)for j in range(2,a)for k in (['B'] if j==2 else ['A','B']))
    new=[(a,j,k,pl['order'][a],pl['order'][j],*pl['charts'][str(a)]['t'])for a,j,k,*_ in old]
    return old,new
def main():
    rd=b.raw()
    p=src/'stack/fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json'
    wr=json.loads(p.read_bytes())['terms']
    terms=base_terms(wr,rd[4])
    assert len(terms)==166
    assert table(terms)==[canonical(1<<i,1<<j)for i in range(24)for j in range(24)]
    a,r=chart_lists()
    maps={'68':compare(a,'68',terms),'76':compare(r,'76',terms)}
    assert len(maps['68'])==len(maps['76'])==180
    path=root/'results'/'transport.json'
    path.write_text(json.dumps(maps,separators=(',',':'))+'\n')
    doc=dict(validated_physical_archived_68=len(a),recovered_from_placement_76=len(r),pairs_per_map=576,
             same_input_rows=sum(i==j for i,j in zip(a,r)),t_count=geom.cache_info().currsize,universal_rank=len(terms),
             lifted_dims=[24,24,60],maps_sha256=sha(path),original_wr_sha256=sha(p),
             projection_term_counts=collections.Counter(o['physical_terms']for z in maps.values()for o in z))
    print(doc)
    (root/'results'/'transport_check.json').write_text(json.dumps(doc,indent=2)+'\n')
    (root/'results'/'universal_terms.json').write_text(json.dumps(terms)+'\n')
if __name__=='__main__':main()
