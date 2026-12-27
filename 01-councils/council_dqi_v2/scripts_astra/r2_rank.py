"""Exact arbitrary-depth exclusion for the nominated GF16 witness and smaller fixed cores."""
from r2_base import *
def canonical(A):
    a=rows(A)
    for i in reversed(range(len(a))):
        for j in range(i):
            if a[j]^a[i]<a[j]:a[j]^=a[i]
    return a
def polar(t,n=8):
    a=anf(t,n)
    return sum(((a>>((1<<i)|(1<<j)))&1)<<(8*i+j) for i in range(n) for j in range(n) if i!=j)
def mr(m):return rank([(m>>(8*i))&255 for i in range(8)])
def first_two(B,F):
    # A+span(B) is available, all entries vanish at zero. F is the still
    # desired output space. Any two additional ANDs either have independent
    # inputs from the base, or combine as (g+A)(B'+b) plus a base signal.
    nv=len(B);k=rank(B+F)-rank(B)
    assert rank(B)==nv
    d=collections.Counter()
    ones=(1<<256)-1
    for u in span(B)[1:]:
        for f in (u,u^ones):
            V=[f]+[x&f for x in B]
            d[rank(V+[x&f for x in F])-rank(V)]+=1
    # Column elimination of the *full truth functions* finds ALL ways a
    # quadratic in the available signals can equal an output modulo them.
    pairs=list(itertools.combinations(range(nv),2))
    hv=[B[i]&B[j] for i,j in pairs]
    piv={};kernel=[];targets=[]
    for i,x in enumerate(B+hv+F):
        e=1<<i
        while x:
            t=x.bit_length()
            if t not in piv:piv[t]=(x,e);break
            y,c=piv[t];x^=y;e^=c
        if not x:
            sig=e>>nv & ((1<<len(hv))-1)
            if i<nv+len(hv):kernel.append(sig)
            else:targets.append(sig)
    # Select a basis of the still missing F classes, modulo the kernel.
    ker=rows(kernel)
    T=rows([mod(e,ker) for e in targets])
    assert len(T)==k
    def matrix(v):
        m=0
        while v:
            a=v&-v;i,j=pairs[a.bit_length()-1];v^=a
            m|=(1<<(nv*i+j))|(1<<(nv*j+i))
        return m
    def rank_alt(m):
        n=nv;mask=(1<<n)-1
        return rank([(m>>(n*i))&mask for i in range(n)])
    null=span(list(map(matrix,ker)))
    low=[];cand=set();wedge_count=0;truth_map=rows(B+F)
    for q in span(T)[1:]:
        least=100;mat=matrix(q)
        for v in null:
            x=mat^v;r=rank_alt(x)
            least=min(least,r)
            if r>4:continue
            assert r==4
            wedge_count+=1
            L=span(rows([(x>>(nv*i))&((1<<nv)-1) for i in range(nv)]))
            decomp=0
            for i,j in itertools.combinations(sorted(L[1:]),2):
                if (i^j)<=j:continue
                a=sum((((i>>l)&1)*j^((j>>l)&1)*i)<<(nv*l) for l in range(nv))
                if rank_alt(x^a)==2:
                    decomp+=1
                    cand.add(mod(word(B,i)&word(B,j),truth_map))
            assert decomp==20
        low.append(least)
    hist=collections.Counter()
    for c in cand:
        assert c
        h=anf(c,8)
        dmax=max(j.bit_count() for j in range(256) if h>>j&1)
        if dmax<=2:
            V=rows([polar(z) for z in truth_map+[c]])
            hist['quadratic_'+str(rank([z for z in span(V)[1:] if mr(z)==2]))]+=1
        else:hist['higher_'+str(dmax)]+=1
    assert len(truth_map)==nv+k
    return dict(dim=nv,remaining=k,preimages_4=wedge_count,classes=dict(hist),fiber_rank=dict(d),all_fibers=sum(d.values()),kernel=len(ker),
                combinations=len(low)*len(null),min_alternating_ranks=dict(collections.Counter(low)),
                excluded=min(d)==k and all(key.startswith('quadratic_') and int(key[-1])<8 for key in hist))
def fixed():
    X=variables(8);F=coords(lambda x:F4.mul(x&15,x>>4),8,4)
    A=[word(X,w)&word(X,w<<4) for a,b in [(1,12),(14,8),(15,4)] for w in (a,b,a^b)]
    assert rank(X+F+A)==rank(X+A)==17 and all(mr(polar(t))==8 for t in span(F)[1:])
    Fp=[polar(t) for t in F];Ap=[polar(t) for t in A]
    result={}
    for k in (6,5,4):
        types0=collections.Counter();details=[]
        for ids in itertools.combinations(range(9),k):
            pre=rows([Ap[i] for i in ids]+Fp);p=len(pre)
            if p>8:types0['rank>8']+=1
            elif p==8:
                # Any added gate belongs to this quadratic space, modulo affine.
                # If uv is quadratic, its four fibers are quadratic indicators.
                # A nonempty member has weight >=1/4. All four nonempty implies
                # every member has weight 1/4 and quadratic polar rank two.
                # An empty member implies uv already lies in the old span.
                q=rank([z for z in span(pre) if mr(z)==2])
                assert q<8
                types0['saturated_decomposable_rank_'+str(q)]+=1
            else:
                assert p==7 and k==4
                proof=first_two(X+[A[i] for i in ids],F)
                assert proof['excluded']
                print('exception',ids,proof)
                types0['two_gate_excluded' if proof['excluded'] else 'two_gate_unresolved']+=1
                details.append([ids,proof])
        assert sum(types0.values())==math.comb(9,k)
        result[k]=dict(tested=sum(types0.values()),types=dict(types0),exceptions=details)
        print(k,result[k]['types'])
    return result
def witness():
    X=variables(8);F=coords(lambda x:F4.mul(x&15,x>>4),8,4)
    mats=[186,72,117,83,163,214]
    l,p,q,r,u,v=[word(X,m) for m in mats]
    g,j=p&q,u&v
    h=(l^g)&(r^j)
    A=anf(h,8)
    hist=collections.Counter(i.bit_count() for i in range(256) if A>>i&1)
    H=[g,j,h]
    assert [mr(polar(t)) for t in H]==[2,2,8]
    assert rank(X+H+F)==15 and rank([p,q,u,v])==3
    proof=first_two(X+H,F)
    assert proof['excluded']
    # Exhibit an invertible linear change that reduces the reported quadratic
    # truncation rank. The cubic obstruction remains.
    basis=[]
    for a in mats+[1<<i for i in range(8)]:
        if rank(basis+[a])>len(basis):basis.append(a)
    inverse=[None]*256
    for x in range(256):inverse[sum(parity(x&m)<<k for k,m in enumerate(basis))]=x
    hh=tt(lambda x:h>>inverse[x]&1,8)
    new=mr(polar(hh))
    print('witness',hist,'new rank',new,proof)
    return dict(masks=mats,degree_histogram=hist,quadratic_rank=8,support_rank=rank(mats),
                basis=basis,rebased_rank=new,formal=proof)
if __name__=='__main__':dump('rank.json',dict(neon=witness(),frozen=fixed()))
