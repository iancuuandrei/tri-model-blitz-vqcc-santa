"""Small independent certificates for a 35-helper and a 36-helper stream, and retained synthesis.
The emitted masks and traces are arithmetic checks. No full circuit is generated.
"""
from r2_phase import *
def liftdata():
    src=readzip('neon_kernels.py')
    L=src[src.index('def _gf4_mul'):src.index('def compact_inverse_twelve_61')]
    L=re.sub('^ +from (field_tensor|tower_inverse) import .*$', '',L,flags=re.M)
    ns=dict(cache=cache,F6=F6,F12=F12,apply_linear=linear,invert_binary_columns=invcols,rows_from_columns=lambda x:transpose(x,len(x)))
    exec(L,ns)
    return ns['gf64_lift_data'](),ns['gf4096_lift_data']()
def factor_table(d):
    n=d['deg'];f=F12 if n==12 else F6
    m=(1<<n)-1;norm=d['norm_terms_r'];pair=d['pair_terms'];rw=d['raw_rank']
    assert len(norm)==3*d['K'] and len(pair)==5*d['K']
    assert all(l!=r and l and r for l,r,w in pair)
    assert rank(d['M_rows'])==2*n and rank(d['raw_to_target'])==rw
    def evalpair(x):
        a,b,g=x&m,(x>>n)&m,x>>(2*n)
        nr=product(norm,x)
        assert nr&m==f.mul(a,b)
        raw=linear(d['M_rows'],nr>>n)
        assert raw==reduce(xor,(d['raw_to_target'][i//3] for i,(l,r,w) in enumerate(norm) if parity(l&x)&parity(r&x)),0)
        t=word(d['lin_a_cols']+d['lin_b_cols'],x&((1<<(2*n))-1))^product(pair,x)
        assert raw^t==f.mul(a,g)|(f.mul(b,g)<<n)
        return raw,t
    # Degree <=2 on 3n independent bits, including the zero vector.
    values=[sum(1<<j for j in c)for k in range(3)for c in itertools.combinations(range(3*n),k)]
    for x in values:evalpair(x)
    return evalpair,dict(raw=rw,terms=len(norm),scale=len(pair),identities=len(values))
def reduced():
    # Verify the ACTUAL 11-helper inversion schedule on all 64 inputs,
    # including the phase of each measured signal as a formal variable.
    from itertools import combinations
    X=variables(6)
    def norm(x):return F3.square(x&7)^F3.mul(x&7,x>>3)^F3.mul(5,F3.square(x>>3))
    def w(x):return fieldinv(F3,norm(x))
    packed=[X,coords(w,6,3),coords(lambda x:F3.mul(x&7,w(x)),6,3),coords(lambda x:F3.mul(x>>3,w(x)),6,3)]
    raw,lin,gates=rawdata()
    source=readzip("half_search.py")
    zz={};exec(source[source.index("def rref("):source.index("def hessian(")],zz)
    canon=zz["rref"];rowrep=zz["rowrep"]
    ns=dict(cache=cache,combinations=combinations,pack=packed.__getitem__,lin=word,rref=canon,rowrep=rowrep,GATES=gates,
        geometry=lambda:(None,None,raw))
    t=readzip('reduced17.py')
    exec(t[t.index('ORDER='):t.index('def reduced17(')],ns)
    cur=X+packed[1]+[word(X,l)&word(X,r<<3)for l,r in raw]
    dels=0;peak=len(cur)
    for ((l,r,w),mat,er) in ns['schedule']():
        assert w==1<<len(cur) and rank(mat)==len(cur)+1 and 0<l<w and 0<r<w and l!=r
        cur=cur+[word(cur,l)&word(cur,r)]
        peak=max(peak,len(cur));cur=[word(cur,m)for m in mat]
        for m in er[::-1]:
            z=cur.pop();assert z==word(cur+[a&b for a,b in combinations(cur,2)],m);dels+=1
    assert peak<=17 and cur==X+[a^b for a,b in zip(packed[2],packed[3])]+packed[3]
    assert [word(cur,1<<i) for i in range(6)]==X
    return dict(peak_extra=peak-6,formal_debts=dels,inputs=64)
def verify():
    rd=reduced();d6,d12=liftdata()
    f6,k6=factor_table(d6);f12,k12=factor_table(d12)
    print(rd,k6,k12)
    to,fr,d=tower(F12,F6)
    e=lambda v:linear(fr,v)
    # Cost of recovering C[0] from live N. All six columns are independent.
    projection=[sum((F6.mul(1<<i,1<<j)&1)<<i for i in range(6))for j in range(6)]
    assert rank(projection)==6
    assert d6['raw_rank']<=5
    def normc(v):
        a=linear(to,v);x,y=a&63,a>>6
        return F6.square(x)^F6.mul(d,F6.square(y))^F6.mul(x,y)
    def lift(x,h):
        a,b=linear(to,x)&63,linear(to,x)>>6
        raw,t=f6((a|(b<<6))|(h<<12));u=raw^t
        return e(u^(u>>6))
    for n in range(4096):
        a,b=linear(to,n)&63,linear(to,n)>>6
        c=normc(n)
        assert c==linear(to,F12.pow(n,65))
        assert c&1==parity(a&word(projection,b))^((F6.square(a)^F6.mul(d,F6.square(b)))&1)
        w=fieldinv(F6,c);z=lift(n,w)
        assert z==fieldinv(F12,n)==M(F12.pow(n,64),e(w))
        assert normc(z)==w
    sc=readzip('!scalar_inverse_phase.py')
    ns={'FIELD':F6,'cache':cache}
    exec(sc[sc.index('GATES='):sc.index('FIELD=')]+sc[sc.index('def trace('):sc.index('def independent(')],ns)
    assert ns['certificate']() and all((l|r)<1024 for l,r in ns['GATES'][4:])
    for c,m in itertools.product(range(64),repeat=2):
        to6,fr6,_=tower(F6,F3)
        dual=[column(F6,x)for x in [1,2,4,8,16,32]]
        mu=linear(invcols(dual),word(to6,m))
        assert trace(F6,F6.mul(mu,fieldinv(F6,c)))==parity(m&linear(to6,fieldinv(F6,c)))
        assert trace(F6,fieldinv(F6,F6.mul(c,fieldinv(F6,mu))))==parity(m&linear(to6,fieldinv(F6,c)))
    # Randomly lifted 24-bit values including square roots in the base field,
    # so every norm value occurs. Include 0 in reciprocal tests and explicitly
    # treat singular multiplication as outside the ordinary closing contract.
    rng=Random(705631);bad=0;cases=0;phase_terms=0
    for s in [F12.sqrt(x) for x in range(4096)]+[rng.getrandbits(24)for i in range(4096)]:
        n=mul24(s,bar(s));c=normc(n);w=fieldinv(F6,c);z=lift(n,w)
        raw,t=f12(s|(z<<24))
        res=bar(raw^t)
        assert res==inv24(s)
        k=rng.getrandbits(24);h=rng.getrandbits(12)
        p=parity(res&k)^parity(z&h);q=parity(mul24(bar(s),z)&k)^parity(z&h)
        for j in range(2):
            u,v=rng.getrandbits(24),rng.getrandbits(24)
            p^=parity(mul24(u,res)&v)
            q^=parity(mul24(u,bar(raw))&v)^parity(mul24(u,bar(t))&v)
            phase_terms+=1
            if j==0:bad+=mul24(u,bar(raw))!=0
        assert p==q
        if not s:continue
        y=rng.getrandbits(24)
        old=mul24(s,y);ny=mul24(bar(s),old);cy=mul24(F12.pow(n,64),ny)
        got=mul24(e(w),cy)
        assert got==y and mul24(s,got)==old and mul24(n,got)==ny and mul24(e(c),got)==cy
        # The sequential second closing must also pay earlier masks of
        # N times U and of inv(N). The latter transfer needs special care.
        a,u=rng.getrandbits(24),rng.getrandbits(24)
        U=mul24(s,u);V=old^mul24(a,u)
        assert mul24(bar(s),U)==mul24(n,u) and V^mul24(a,u)==old
        assert lift(n,w)==z
        cases+=1
    # Pricing depends on the exact placement of the earlier inverse mask, see patch.
    width=dict(fresh57=max(6+k6['raw']+11,6+12),
               np321=max(24,12+6+11,12+6+6+6),
               stream179=max(13,12+6+k6['raw']+11,12+5+6+12),
               stream173=max(13,12+6+k6['raw']+11,12+6+6+12))
    T=dict(fresh57=15+17+25,np321=99+42+84+15+17+60+4,
           stream179=42+15+17+25+70+6+4,stream173=42+15+17+25+70+4)
    assert width['stream179']==35 and width['stream173']==36 and T['stream179']==179
    return dict(reduced=rd,lift6=k6,lift12=k12,norm_inputs=4096,phase_tests=phase_terms,
                paid_closings=cases,raw_negative_controls=bad,restore_projection=projection,
                width=width,T=T)
if __name__=='__main__':
    data=verify();print(data);dump('wide.json',data)
