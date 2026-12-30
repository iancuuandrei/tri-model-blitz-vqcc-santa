"""Certificates for explicit threshold production from q and the chosen digits.
The location of a stripe is not constrained. The stronger model requires
generating thresholds without using R as extra nonlinear side information.
"""
from integer import *
from budget import word,pack,rank
def degree_tables():
    ds=np.load(here/'state5.npy',mmap_mode='r')
    D,P,q,k=ds[1048575:,:4].T
    assert np.all(k==0)
    # Restrict to q=32..47 so four divisor bits are unconstrained, and k=0.
    # In the regular half of each first branch the first two decisions are
    # complementary. Fix a few more high input digits and then take all terms
    # of each remaining coordinate cube by the binary Moebius transform.
    lo=(q<48)&(D>=-(1<<19))&(D<1<<19)
    q=q[lo].astype(np.int64);D=D[lo].astype(np.int64)
    assert np.min(q)==32
    result=[]
    for j in range(20):
        # column z encodes sign1 .. signj. sign0=NOT sign1.
        m=max(j,1)
        z=(D>>(20-m))&((1<<m)-1)
        occupied=np.bincount((z<<4)|(q&15),minlength=1<<(4+m)).astype(bool) if j<=15 else None
        best=[0]*18;witness=[None]*18
        for free in range(m,-1,-1):
            if occupied is None or free+4<max(best) and free<m-3:break
            ok=occupied.reshape(-1,1<<(4+free)).all(axis=1)
            if ok.sum()==0:continue
            # A handful of verifiable subcubes is enough for lower bounds.
            chosen=np.flatnonzero(ok)
            if len(chosen)>6:chosen=chosen[np.linspace(0,len(chosen)-1,6).astype(int)]
            for high in chosen:
                dim=4+free
                codes=np.arange(1<<dim,dtype=np.int64)
                v=codes&15
                lab=(int(high)<<free)|(codes>>4)
                c=(65+2*v)<<4
                a=np.zeros_like(c)
                s0=1-(lab>>(m-1))
                for i in range(j+1):
                    neg=s0 if not i else (lab>>(j-i))&1
                    step=(1-2*neg)*(1<<(19-i))
                    if i==j:break
                    a+=step
                T=np.abs(threshold(c,a+step)-threshold(c,a))
                for i in range(dim):
                    y=T.reshape(-1,2,1<<i);y[:,1]^=y[:,0]
                weights=np.bitwise_count(codes)
                for b in range(18):
                    if best[b]>=dim:continue
                    deg=np.where((T>>b)&1,weights,0)
                    ip=int(deg.argmax())
                    if int(deg[ip])>best[b]:
                        best[b]=int(deg[ip])
                        witness[b]=dict(free=free,fixed=int(high),monomial=ip)
            if m-free>=3:break
        result.append(dict(j=j,degree=best,witness=witness))
    return result
def run():
    cert=degree_tables()
    (here/'degree5.json').write_text(json.dumps(cert,indent=2)+'\n')
    print([max(d['degree'])for d in cert],flush=True)
    x=np.unique(np.r_[np.arange(1,257),np.arange(1<<20,(1<<20)+256),np.random.default_rng(11611).integers(1,N+1,6144)])
    n,q,k=inputs(x,5);c=(2*q+1)<<4
    a=np.zeros_like(n);r=n-c*c
    trace=json.loads((here/'check5.json').read_bytes())
    plan=json.loads((here/'price5.json').read_bytes())
    one=(1<<len(x))-1
    fixed=[one]+word(q,5)+word(k,4)
    output=[]
    for j in range(20):
        w=1<<(19-j)
        minus=(r<0).astype(np.int64)
        nex=a+(1-2*minus)*w
        old=r;r=n-threshold(c,nex)
        T=np.abs(old-r);a=nex
        lo,hi=trace['residual_ranges'][j]
        width=int(max(hi,-lo-1)).bit_length()+1
        mask=(1<<width)-1
        fixed.append(pack(minus))
        A=(old^((minus-1)&mask))&mask
        B=(r^((minus-1)&mask))&mask
        assert np.array_equal((A+T)&mask,B)
        bits=word(T,width);pre=word(A,width);post=word(B,width)
        def cut(i):
            z=fixed+post[:i]+pre[i:]
            if i and i<width:
                low=(1<<i)-1
                carry=((A&low)+(T&low))>>i
                assert np.array_equal(carry,(((B^mask)&low)+(T&low))>>i)
                z.append(pack(carry))
            return z
        states=[cut(i)for i in range(width+1)]
        rk=[rank(z)for z in states]
        dp=[(0,[])]+[(10**8,[])for i in range(width)]
        fw=dp.copy();rv=dp.copy()
        for b in range(1,width+1):
            for l in range(b):
                sky=bits[l:b];X=states[l];Y=states[b]
                sx=rank(X+sky);sy=rank(Y+sky)
                if max(sx,sy)-1>35:continue
                need=max(0,max(cert[j]['degree'][l:b])-1)
                # The stripe is produced fresh from q and decision digits.
                # All other work wires are clean before the addition starts.
                # Carries and outputs can then share arbitrary nonlinear gates.
                cr=rank(X+Y+sky+[states[i][-1]for i in range(l+1,b+(b<width))])
                lf=max(sx-rk[l],need)+(cr-sx)
                lr=max(sy-rk[b],need)+(cr-sy)
                for tab,cost in [(fw,lf),(rv,lr),(dp,lf+lr)]:
                    if tab[l][0]+cost<tab[b][0]:tab[b]=(tab[l][0]+cost,tab[l][1]+[b])
        output.append(dict(j=j,width=width,degree=max(cert[j]['degree'][:width]),cost=dp[-1][0],cutpoints=dp[-1][1],forward=fw[-1],reverse=rv[-1]))
    cost=sum(v['cost']for v in output)
    data=dict(restriction='Separate synthesis from q and signed prefix on both traversals. Recomputed contiguous stripes. Each carry recurrence starts with clean remaining scratch. Threshold signals can be arbitrarily affine-encoded.',
          independent_forward=sum(v['forward'][0]for v in output),independent_reverse=sum(v['reverse'][0]for v in output),
          sample_rank=len(x),k0_full_cubes=True,threshold_lower=cost,
          conditional_floor=35*(plan['remaining_before_threshold']+cost),
          headroom=plan['budget_lt']-cost,rows=output)
    (here/'degree_price5.json').write_text(json.dumps(data,indent=2)+'\n')
    print(cost,data['conditional_floor'],data['headroom'],flush=True)
if __name__=='__main__':run()

