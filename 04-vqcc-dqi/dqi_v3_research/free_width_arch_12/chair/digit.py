# SPDX-License-Identifier: Apache-2.0
"""Two in-place products with a common constant-on-wires quadratic pivot.
Four orientations. HMR for a direct product is paid via the two pieces of the
reciprocal, one at a time. No stand-alone 24-bit inverse is needed.
"""
from place import *
from functools import cache
from pivot import mulTerms
@cache
def tensor():
    # Degree 6 over the embedded subfield of order 16. Two Karatsuba
    # levels inside it and eleven ordinary evaluation points.
    x=next(k for k in range(2,4096) if M.mul(k,k)==(k^1))
    z=next(k for k in range(2,4096) if M.mul(k,k)==(k^x))
    base=[1,x,z,M.mul(x,z)]
    def lift(v,b):
        r=0
        for bit in g.bits(v):r^=b[bit]
        return r
    field=[lift(k,base) for k in range(16)]
    reverse={j:i for i,j in enumerate(field)};assert len(reverse)==16
    powers=[1]
    for _ in range(10):powers.append(g.mul24(powers[-1],4096))
    to_rows=g.invert_cols([g.mul24(c,h) for c in powers[:6] for h in base])
    points=field[:11];V=np.array([powrow(p,11) for p in points],np.int32)
    w=mp.mat_inv(V)
    terms=[]
    for j in range(11):
        ev=[0]*4
        for b in range(24):
            u=g.apply_rows(to_rows,1<<b)
            val=0
            for a in range(6):
                val^=M.mul(field[(u>>(4*a))&15],int(V[j,a]))
            for k in g.bits(reverse[val]):ev[k]|=1<<b
        out=0
        for i,col in enumerate(powers):out^=g.mul24(col,int(w[i,j]))
        for hi,w1 in ((1,1^z),(2,x),(3,z)):
            for lo,w2 in ((1,1^x),(2,1),(3,x)):
                control=lift((lo if hi&1 else 0)^(lo<<2 if hi&2 else 0),ev)
                terms.append((control,control,g.mul24(out,M.mul(w1,w2))))
    assert len(terms)==99 and all(a and b and k for a,b,k in terms)
    for i in range(24):
        for j in range(24):
            a=0
            for l,r,k in terms:
                if ((l>>i)&(r>>j)&1):a^=k
            assert a==g.mul24(1<<i,1<<j)
    return terms

def both(w):return w[0]+w[1]

def mul_digit(s,c,x,inv):
    if inv:add(s,c[1],c[0])
    t=s.alloc(24);s.emit_bipartite(both(c),both(x),t,tensor())
    if inv:add(s,c[1],c[0])
    s.swap(t,both(x))
    return s.hmr(t)

def enter_chart(s,x,out):
    # H=[[0,1],[1,1]] conjugates the product into its field transpose.
    if out:add(s,x[1],x[0])
    s.swap(x[0],x[1])
    if not out:add(s,x[1],x[0])

def pay_direct(s,c,inv,items):
    for i in (0,1):
        a=s.alloc(12)
        if i==0:add(s,c[1],c[0])
        xorprod(s,c[i],inv,a)
        # Coordinate i of conj(c)/norm(c) contributes to both product words.
        for x,m in items:
            if i==0:
                payprod(s,a,x[0],m[:12]);payprod(s,a,x[1],m[12:])
            else:
                delta=[(l,r,M.mul(k,2048)) for l,r,k in mulTerms[12]]
                s.pay_bipartite_hmr(a,x[1],m[:12],delta)
                add(s,x[1],x[0]);payprod(s,a,x[0],m[12:]);add(s,x[1],x[0])
        h=s.hmr(a);payprod(s,c[i],inv,h);s.settle(h)
        if i==0:add(s,c[1],c[0])
    for x,m in items:s.settle(m)

def service(s,c,den,payload,up,rev):
    old=s.hmr_targets.copy(),s.hmr_paid.copy()
    start=s.t_count()
    if up!=rev:enter_chart(s,payload,False)
    tasks=[(den,not up),(payload,not rev)]
    changes=[(x,div,mul_digit(s,c,x,div)) for x,div in tasks]
    v=s.alloc(12)
    l,r=g.norm_cols(12,2048)
    s.xor_linear_cols(c[0],v,l);s.xor_linear_cols(c[1],v,r)
    xorprod(s,c[0],c[1],v)
    inv=make(s,v,False)
    directs=[]
    for x,div,m in changes:
        if div:
            for a in x:scale(s,v,inv,a,True)
            s.pay_bipartite_hmr(both(c),both(x),m,tensor());s.settle(m)
        else:directs.append((x,m))
    if directs:pay_direct(s,c,inv,directs)
    clear(s,v,inv,False)
    h=s.hmr(v)
    s.pay_linear_hmr(c[0],h,l);s.pay_linear_hmr(c[1],h,r);payprod(s,c[0],c[1],h);s.settle(h)
    if up!=rev:enter_chart(s,payload,True)
    assert old==(s.hmr_targets,s.hmr_paid)
    assert s.t_count()-start==198+144+84*sum(int(div) for x,div in tasks)+84*int(bool(directs))
    return s.t_count()-start

def cut17(d,p):
    x=ref.sqrt_table[d];a=x[::2];b=x[1::2]
    c=rem(a,b);u=ref.sqrt_table[p]
    t=mul(u[-1],I[b[17]])
    U=u[:34:2]^mul(b[:17],t);V=u[1:34:2]
    f=mp.const('top',mp.const('pack',np.vstack((U,V)),False,False),False,False)
    f=f[:-1]^mp.lin(mp.TOP,mul(b[:17],mul(f[-1],I[b[17]])))
    z=mp.const('grid',c,False,False)[:2]
    empty=~z.any(axis=0);assert not c[:,empty].any()
    z[0,empty]^=b[-1,empty]
    return np.vstack((z,mp.const('grid',b,False,False)[:2],mp.const('grid',f,False,False)[:2]))
def group(z,up,rev):
    n=z.shape[1];c=z[:2];bb=z[2:4];v=z[4:]
    inv=mp.reciprocal(c);a=mp.ext(c if up else inv,bb);b=mp.ext(c if rev else inv,v,up!=rev)
    target=np.vstack((c,a,b))
    # One permanent marker bit and 71 occupied words. Untouched words
    # are counted as data. Mixed spectators are compared after each run.
    W=[list(range(12*i,12*(i+1))) for i in range(6)]
    payload=pack(z)+[0]*(852-72)+[(1<<n)//3]
    s=g.ExactGateSim(payload,n,36,853);before=s.v.copy()
    used=service(s,W[:2],W[2:4],W[4:6],up,rev)
    equal(s,W,target);s.check_clean()
    assert s.v[72:853]==before[72:853]
    a=s.next_mid;ops=s.ops.copy();phase=ag.phase_probe(s,72);after=s.ops.copy()
    price=service(s,W[:2],W[2:4],W[4:6],not up,not rev)
    return ag.measurement(s,before,phase,ops,a,n,used,price,after)
def main():
    check7();quick='--fast' in sys.argv
    rows,p=dw.data()
    stop=1750 if quick else len(rows);parts=[]
    for i in range(0,stop,2048):
        sl=slice(i,min(stop,i+2048))
        parts.append(cut17(rows[sl,:36].T.astype(np.int32),p[sl].T.astype(np.int32)))
    v=np.hstack(parts)
    t=np.arange(1,4096,dtype=np.int32);w=np.zeros_like(t)
    rng=np.random.default_rng(763011)
    extra=np.vstack((np.hstack((t,w,t)),np.hstack((w,t,t)),rng.integers(0,4096,(4,len(t)*3),dtype=np.int32)))
    z=np.hstack((v,extra))
    stats={}
    for up,rev in ((False,False),(False,True)):
        r=group(z,up,rev);stats[str(int(rev))]=r
        print('VERIFIED',len(z[0]),r['peak_Q'],r['forward_T'],r['return_T'],r['sign_lane_pairs'],flush=True)
    total=sum(r['forward_T']+r['return_T'] for r in stats.values())
    finish12('digit',dict(cohorts=dict(reference=stop,synthetic=extra.shape[1]),ports=stats,sha_input=sha(z),modes_T=total,tensor_basis=576,
       scope='Two simultaneous extension digit maps at clock 17 on reference pairs, both transpose choices and inverses, plus directed nonzero divisors.'),
       dict(build=False,new_score=None,net_saving=None,full_Q=None,full_T=None,
              missing=['other clocks, nonzero multiples of Q, integration, raw moments and qualification']))
if __name__=='__main__':main()
