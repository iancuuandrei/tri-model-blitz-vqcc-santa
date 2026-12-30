# SPDX-License-Identifier: Apache-2.0
from math155 import *
import kmb77,build,math
from collections import Counter
def ecount(A,b):
    # Mixed coordinates from complete rows only. Count nonzero matrices
    # of rank 1 or 2 and a nonzero fan. XOR summands form a subset.
    h=A//(1<<b)-1;L=(1<<b)-1
    N=((2**h-1)*(2**L-1)+(2**h-1)*(2**h-2)*(2**L-1)*(2**L-2)//6)*(2**30-1)
    w=0;c=tot=1;D=h*L*30
    while tot<1<<D:
        old=tot
        w+=1;c=c*(N-w+1)//w;tot+=c
    return dict(mixed_bits=D,minimum_to_cover_all=w,log2_fraction_previous=math.log2(old)-D,log2_fraction_174=math.log2(sum(math.comb(N,i) for i in range(175)))-D if b==4 else None)
def mc(A):
    gates=1;t=0
    free=17
    while gates<<(30*(free+t))<1<<(30*A):
        old=gates<<(30*(free+t))
        d=16+t;gates*=1+(2**d-1)*(2**d-2)//6;t+=1
    return dict(ordered_planes_unlimited=t,log2_fraction_previous=math.log2(old)-30*A)
def audit_plan(k):
    p=plan(k)
    eq=kmb77.encode_kmb(list(build.compile_plan(src/f'inputs/b{k}.jsonl')))==raw(k)
    assert eq
    x,y=endpoints(k)
    # Pair (H,L) represents a pure-high XOR pure-low control. H includes constant,
    # L is an 8-entry low truth table with zero at the origin.
    vals={128:((1<<185)-1,0)}
    vals.update({i:(0,pack(np.arange(8)>>i&1)) for i in range(3)})
    vals.update({i:(v,0) for i,v in base(k,1473,3).items()})
    low=hi=0;paired=[];fans=[];powers=[]
    def parts(v):
        return dot(v,{q:a for q,(a,b) in vals.items()}),dot(v,{q:b for q,(a,b) in vals.items()})
    for i,(tag,*r) in enumerate(p):
        if tag=='product':
            a,b,t,u,v,out=r
            u,v,out=[int(c,16) for c in (u,v,out)]
            F,f=parts(u);G,g=parts(v)
            if t>=46:
                assert not (F and g or G and f) and out==1<<t
                vals[t]=F&G,f&g
                if f&g:low+=1
                else:hi+=1
            else:
                mask=(1<<184)-1
                R=rank([(((F&mask)^(mask*(F&1)))*((g>>j)&1))^(((G&mask)^(mask*(G&1)))*((f>>j)&1)) for j in range(1,8)])
                paired.append(R);fans.append(out)
                powers.extend([sum(out<<(35*j) for j in each(z>>1)) for z in [f,g]])
        elif tag=='add':
            a,out=r;out=int(out,16)
            for t in each(out):
                if t>=46:
                    h,l=vals[t];h1,l1=vals[a];vals[t]=h^h1,l^l1
        else:del vals[r[0]]
    return dict(rebuilt_bytes_equal=eq,low=low,high=hi,writes=len(paired),rank_histogram=Counter(paired),fan_rank=rank(fans),fan_low_span=rank(powers),hash=sha(raw(k)))
def tri_stats(k,A,l,m):
    b=l+m;H=A>>b;M=1<<m;L=1<<l
    x=mixed(k,A,b)
    # h x middle rank per fixed ANF selector and output component
    mats=[]
    for z in range(L):
        for r in range(30):
            mats.append(rank([sum(((x[h][z+L*i]>>r)&1)<<i for i in range(1,M)) for h in range(1,H)]))
    R=rank([sum(x[h][z+L*i]<<(30*z) for z in range(L)) for h in range(1,H) for i in range(1,M)])
    P=rank([sum(x[h][z+L*i]<<(30*(i-1)) for i in range(1,M)) for h in range(1,H) for z in range(1,L)])
    Q=rank([sum(x[h][z+L*i]<<(30*(z-1)) for z in range(1,L)) for h in range(1,H) for i in range(1,M)])
    basecost=H-rank([v&((1<<H)-1) for v in base(k,A,b).values()])+M-1-m+L-1-l
    return dict(split=[l,m,11-b],bank_count=H,decoder_floor=basecost,rank_histogram=Counter(mats),per_output_floor=basecost+sum((r+1)//2 for r in mats)+30*(L-1),hm_rank=R,hl_rank=P,hm_nonconstant=Q,CP_no_sharing_floor=basecost+2*max(P,Q),shared_intermediate_floor=basecost+R+(Q+1)//2)
def degrees(k,A):
    data=np.zeros(2048,dtype='int64')
    data[:A]=target(k,A)
    anfvals=anf(data.reshape(1,2048),11)[0,:A].tolist()
    d=[max(i.bit_count() for i,c in enumerate(anfvals) if c>>j&1) for j in range(30)]
    hi8=rank([v for i,v in enumerate(anfvals) if i.bit_count()>8])
    hi4=[v for i,v in enumerate(anfvals) if i&15==15 and i>>4]
    # On a downset ANF is unique. The coefficient on the four low bits
    # in a degree four polynomial on (address, carriers) must be constant.
    return dict(degree=Counter(d),rank_above_8=hi8,rank_high_times_low4=rank(hi4),witness=next([i,v] for i,v in enumerate(anfvals) if i.bit_count()>8 and v))
def bounds47(k,A,full):
    g=mixed(k,A,4)
    h=A//16
    free=rank([x&((1<<h)-1) for x in base(k,A,4).values()])
    G=[rank(rows(g,v)) for v in groups]
    rh=rank(rows(g,list(range(1,16))))
    rlow=rank([sum(r[i]<<(30*n) for n,r in enumerate(g)) for i in range(1,16)])
    res=dict(rank_high=rh,rank_low=rlow,high_decode=1+rh-free,low_decode=rlow-4,group_ranks=G,group_floor=1+rh-free+rlow-4+sum((r+1)//2 for r in G))
    if full:
        hist={}
        for d in (3,4):
            hist[d]=Counter(rank(rows(g,U)) for U in itertools.combinations(range(1,16),d))
        r3=(min(hist[3])+1)//2;r4=(min(hist[4])+1)//2
        res.update(rank_over_coordinate_subsets=hist,any_4443_floor=1+rh-free+rlow-4+3*r4+r3,any_33333_floor=1+rh-free+rlow-4+5*r3)
    return res
def summary():
    ans={}
    for A in [1473,1408]:
        print(A,flush=True)
        ans[A]=dict(counts={b:ecount(A,b) for b in (3,4)},mc=mc(A),data={})
        for k in (1,2,3,6,9,11,13):
            r=ans[A]['data'][k]=dict(anf=degrees(k,A),grouped=bounds47(k,A,k==1))
            if A==1473:r['schedule']=audit_plan(k)
            if k==1:r['tri']=[tri_stats(k,A,l,m) for l,m in [(2,3),(2,2),(1,3),(1,2)]]
            print(k,r.get('schedule'),r['grouped'],flush=True)
    save('audit.json',ans)
if __name__=='__main__':summary()

