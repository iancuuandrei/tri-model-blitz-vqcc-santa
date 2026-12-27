"""M11 exact don't-care, ESOP over 4-bit prefixes, [1,2) recode."""
from common import *
from itertools import product
def esop(domain,fun):
    # quotient truth space by free affine functions; shortest path with
    # cost r-1 for an r-literal product on clean ANDs (HMR uncompute).
    import heapq
    xs=list(domain)
    def mask(f):return sum(int(f(v))<<i for i,v in enumerate(xs))
    aff=[mask(lambda x:(x&m).bit_count()%2^c) for m in range(16) for c in (0,1)]
    def cos(t):return min(t^u for u in aff)
    target=cos(mask(fun)); cubes={}
    for pol in product('-01',repeat=4):
        h=sum(t!='-' for t in pol)
        if h<2:continue
        val=cos(mask(lambda x:all(t=='-' or int(t)==(x>>(3-j)&1) for j,t in enumerate(pol))))
        cubes[val]=min(cubes.get(val,(99,'')),(h-1,''.join(pol)))
    todo=[(0,0,())];seen=set()
    while todo:
        d,y,p=heapq.heappop(todo)
        if y in seen:continue
        seen.add(y)
        if y==target:return dict(cost=d,polarity=p)
        for z,(u,s) in cubes.items():
            w=cos(y^z)
            if w not in seen:heapq.heappush(todo,(d+u,w,p+(s,)))
def recode(c,dst,rev):
    # n21 stays unchanged, when n21=0 rotate low 21 up one, wrap one to 0
    q=dst.copy()
    seq=list(range(20,0,-1))
    if rev:seq=seq[::-1];q[0]^=c
    for i in seq:
        v=(q[i]^q[i-1])&c
        q[i]^=v;q[i-1]^=v
    if not rev:q[0]^=c
    return q
def main():
    out={};prefix=set();legal=set();mismatch=0;cnt=0;shifted=0
    for x in chunks():
        n,k=norm(x)
        prefix.update(map(int,np.unique(n>>18)))
        legal.update(map(int,np.unique(x>>18)))
        p=x>>20
        mismatch+=int(np.sum((p==3)))
        c=(1^(n>>21))
        shifted+=int(c.sum())
        y=n<<c
        assert np.all(y>>21==1)
        assert np.array_equal(n,y>>c)
        assert np.array_equal((x>>21)^((x>>20)&1),(x>>20)>0)
        q=[(n>>i)&1 for i in range(21)]
        z=recode(c,q,False)
        for j,r in enumerate(z):assert np.array_equal(r,(y>>j)&1)
        a=recode(c,z,True)
        for r,v in zip(a,q):assert np.array_equal(r,v)
        cnt+=len(n)
        assert np.array_equal((n>=9<<18).astype(I), (n>>21) ^ (((n>>18)&7)==0))
        target=reference(x)
        w=np.array([(math.isqrt((1<<74)//v)+1)>>1 for v in y.tolist()],I)<<k
        theta=w<<(28)
        check(out,'wrong_without_sqrt2_ideal_36',x,theta,target)
        # Exact integer masks for an explicit parity repair. No irrational arithmetic.
        for j in range(36):
            unit=1<<(28+j)
            gain=((math.isqrt(8*unit*unit)+1)>>1)-unit
            assert gain%(1<<61)
            theta+=(((w>>j)&1)&c)*gain
        check(out,'two_rails',x,theta,target)
        y0=np.array([(math.isqrt((1<<74)//v)+1)>>1 for v in n.tolist()],I)
        check(out,'paired_ideal_36',x,y0<<(k+28),target)
    out['two_rails'].update(charge=price(out['two_rails']['margin'],69,1),R=69,T=1,HMR=36,CCX=36)
    out['paired_ideal_36'].update(charge=price(out['paired_ideal_36']['margin'],33,1),R=33,T=1)
    F=lambda a:a>=4
    V=lambda a:a>=9
    d=dict(N=cnt,absent=(1<<22)-N,forbidden11=1<<20,raw11=mismatch,odd_shift=shifted,extra_CSWAP=40,extra_wires=0,
           raw_prefix=sorted(legal),normalized_prefix=sorted(prefix),phase=out,
           OR_all=esop(range(16),F),OR_care=esop(sorted(legal),F),
           root_all=esop(range(16),V),root_care=esop(sorted(prefix),V),root_one_octave=esop(range(4,8),V),
           prefix4_full=esop(range(16),lambda x:x==0),prefix4_legal=esop(sorted(legal),lambda x:x==0))
    print(d)
    dump('care',d,[SRC/'vendor/norm_root.py',SRC/'vendor/root.py'])
if __name__=='__main__':main()
