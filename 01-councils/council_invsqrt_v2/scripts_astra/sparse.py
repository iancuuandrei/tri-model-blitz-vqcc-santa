"""M1a. Exhaustive exact envelopes. One explicit repaired phase graph.
Binary fixed point products here never discard a quantum input."""
from xag import *
import itertools,bisect
def factors(arities,Ks):
    res={}
    for h in arities:
        for fs in itertools.combinations_with_replacement([a*j for a in range(2,7) for j in (1,-1)],h):
            b=sum(map(abs,fs))
            f=math.prod((1<<abs(t))+(1 if t>0 else -1) for t in fs)
            for K in Ks:
                q=f<<(26-b+10-K)
                if q not in res or b<res[q][0]:res[q]=(b,f,K,fs)
    return res
def centers(res):
    r=sorted(res,reverse=True)
    # choose smaller ratio on exact tie
    cuts=[((1<<73)+a*a+b*b-1)//(a*a+b*b) for a,b in zip(r,r[1:])]
    assert cuts==sorted(cuts)
    return r,cuts
def bound(res):
    r,cuts=centers(res)
    x0=0;worst=0;bad=0;wide=0;maxdebt=0;first=0;maxextra=0;extreme=0
    used=set()
    raw_screen={}
    # strongest correction-free quantization over the family on legal n and continuous dyadic target.
    # relative error 1-sqrt(1-e^2) <= 2^-24 iff e^2 <= 2^-23 - 2^-48.
    ideal_limit=math.isqrt(((1<<25)-1)<<96)
    count=0;wbest=0
    for x in chunks(65536):
        n,k=norm(x)
        raw_y=[]
        for X,N0,j in zip(x.tolist(),n.tolist(),np.searchsorted(cuts,n,side='right').tolist()):
            A=r[j]
            used.add(A)
            b,f,K,fs=res[A]
            raw=f*f*N0
            e=abs(A*A*N0-(1<<72))
            if e>worst:worst=e;x0=X
            if e>ideal_limit:
                bad+=1
                if not first:first=X
            w=raw.bit_length()
            wide+=w>34
            maxdebt=max(maxdebt,w)
            maxextra=max(maxextra,(raw>>((raw&-raw).bit_length()-1)).bit_length())
            # folded radicand after moving the missing outside factor inside:
            # S = (2^K)^2 * (1-z)^2/z, z=M^2*n/2^(2K)
            correction=(e*e<<(2*K+6))//((1<<72)*(A*A*N0))
            extreme=max(extreme,correction)
            count+=1
            if len(res)>1000:
                raw_y.append((math.isqrt(A*A*((1<<73)-A*A*N0))+(1<<35))>>36)
        if raw_y:check(raw_screen,'W36',x,(np.array(raw_y,I)<<k)<<28,reference(x))
    assert count==N
    return dict(count=count,all_ratios=len(res),used=len(used),raw_screen=raw_screen,worst_num_over_2pow72=worst,x=x0,max_abs_e=worst/2**72,
        best_continuous_omission_failures=bad,first_failed=first,width_over_34=wide,max_width=maxdebt,
        max_width_after_removing_actual_trailing_zeros=maxextra,max_correction_q6_floor=extreme,worst_choice=res[r[bisect.bisect_right(cuts,int(norm(np.array([x0]))[0][0]))]])
def coarse():
    res=factors((3,4),[10])
    r,cuts=centers(res)
    return [r[bisect.bisect_right(cuts,(max(i,64)<<14)+8192)]>>2 for i in range(256)]
def lookup(g,addr,tab,w):
    # parallel truth-table mux tree; memoized repeated products
    z=[const(v,w) for v in tab]
    for b in addr:z=[g.mux(b,x,y) for x,y in zip(z[1::2],z[0::2])]
    return z[0]
def compiler(tab,degree):
    g=Graph(22)
    p=[1^g.ins[20]^g.ins[21]]
    for j in range(2,11):
        p.append(g.prod(g.prod(p[-1],1^g.ins[23-2*j]),1^g.ins[22-2*j]))
    low=[]
    for i in range(4):
        t=0
        for j in range(1<<i,11,1<<i):t^=p[j-1]
        low.append(t)
    n=list(g.ins)
    for i,b in enumerate(low):n=g.mux(b,([0]*(2<<i)+n)[:22],n)
    counts={'normalization':len(g.gates)}
    f=lookup(g,n[-8:],tab,25)
    ff=lookup(g,n[-8:],[a*a for a in tab],49)
    counts['f_and_f2_tables']=len(g.gates)-sum(counts.values())
    v=g.mul(ff,n,71,bias=1<<36)
    t=v[37:68]  # remove the one in Q31 by modular reduction, known |e|<1/2
    counts['exact_71_bit_product']=len(g.gates)-sum(counts.values())
    coeff=[(-1)**j*math.comb(2*j,j)<<(31-2*j) for j in range(degree+1)]
    h=const(coeff[-1],33)
    for m,c in enumerate(reversed(coeff[:-1])):
        h=g.mul(t,h,64,True,True,(1<<30)+(c<<31))[31:]
        counts['horner'+str(m)]=len(g.gates)-sum(counts.values())
    y=g.mul(f,h,56,bias=1<<28)[29:]
    counts['outside_factor']=len(g.gates)-sum(counts.values())
    w=ext(y,36)
    for i,b in enumerate(low):w=g.mux(b,([0]*(1<<i)+w)[:36],w)
    counts['route']=len(g.gates)-sum(counts.values())
    return g,w,counts
def evaluate(tab):
    f0=np.array(tab,I)
    out={}
    max_abs=0
    for x in chunks():
        n,k=norm(x)
        f=f0[n>>14]
        # split high/low to avoid 71-bit overflow
        z=f*f
        t=(((z>>16)*n+(((z&65535)*n+(1<<36))>>16))>>21)-(1<<31)
        max_abs=max(max_abs,int(np.abs(t).max()))
        assert max_abs<1<<30
        ref=reference(x)
        for d in (1,2,3,4,5,6):
            h=0
            for j in reversed(range(d+1)):
                h=((t*h+(1<<30))>>31)+((-1)**j*math.comb(2*j,j)<<(31-2*j))
            y=(f*h+(1<<28))>>29
            check(out,'degree'+str(d),x,(y<<k)<<28,ref)
    deg=next(i for i in range(1,7) if out['degree'+str(i)]['margin']>0)
    g,w,counts=compiler(tab,deg)
    stats=g.budget(w)
    margin=out['degree'+str(deg)]['margin']
    stats.update(before_dead_code=counts,degree=deg,Z_POW=36,direct_T=1,R=33,charge=price(margin,33,1),score=(stats['CCX']+price(margin,33,1))*stats['Q'])
    # Full bit-packed replay checks the masks and every measurement coefficient.
    for x in chunks(65536):
        n,k=norm(x);f=f0[n>>14];z=f*f
        t=(((z>>16)*n+(((z&65535)*n+(1<<36))>>16))>>21)-(1<<31)
        h=0
        for j in reversed(range(deg+1)):
            h=((t*h+(1<<30))>>31)+((-1)**j*math.comb(2*j,j)<<(31-2*j))
        y=(f*h+(1<<28))>>29
        replay(g,[(x,22)],w,y<<k)
    return dict(arithmetic=out,peak_t_q31=max_abs,distinct_f=len(set(tab)),gate_replay_N=N,sign_failures=0,implementation=stats)
if __name__=='__main__':
    data={}
    for h in [(3,),(4,),(3,4)]:
        data[str(h)]=bound(factors(h,[10]))
        print(h,data[str(h)],flush=True)
    # extremes K<9 or K>12 are pointwise dominated by K=10.
    data['variable_K']=bound(factors((3,4),[9,10,11,12]))
    print(data['variable_K'],flush=True)
    data['repair']=evaluate(coarse())
    print(data['repair'])
    dump('sparse',data,[HERE/'xag.py'])
