"""M6 cut witnesses on actual Cut 9 words, and M2-5 adversarial checks."""
from inverse import *
from fractions import Fraction
def test():
    # For every possible single v-bit disappearance, find x,x' sharing all
    # other code bits. Work k=0 only, and use only valid inputs.
    Seen=np.zeros((128,1<<16),np.uint8)
    dseen=np.zeros((64,1<<17),np.uint8)
    phase={};checklist={};k_seen=[];hits=Counter()
    negative=0;rmin=0;rmax=0;endpoint=0
    for x in chunks():
        n,k=norm(x)
        kr,d,P,D,u,y,v=cr(x)
        take=k==0
        np.bitwise_or.at(Seen,((d[take]>>1)&127,(P[take]&524287)>>3),(1<<(P[take]&7)).astype(np.uint8))
        for j in np.flatnonzero((n==1048576)&(k<=7)):
            k_seen.append([int(r[j]) for r in (x,k,d,P)])
        # Before the tapered MAIN rows, the actual center residue is odd-step signed.
        mid=(1<<27)+u;h=mid//(2*d);res=mid-(2*h+1)*d
        assert np.all((res>=-d)&(res<d))
        table(checklist,'center_main_mod9',((res+(2*h+1)*d)&511)!=0,x)
        # Reconstruct a real Euclidean remainder for the separate, hypothetical
        # undropped fractional division. Compare to the real last two bits.
        s,r=M.div2(d>>1,D)
        ideal_q=(D<<9)//d
        exact=(D<<9)-d*ideal_q
        assert np.array_equal(exact,(-d*ideal_q)&511)
        table(checklist,'real_mod2_vs_euclidean',(r&3)!=(exact&3),x)
        table(checklist,'actualLowIsConstant',((r&1)!=0),x)
        table(checklist,'sign_already_P0',(r<0)!=(1-(P&1)),x)
        fine=((r&1)<<1)|(P&1)
        for j,c in enumerate(np.bincount(fine,minlength=4)):hits['P0_res_key'+str(j)]+=int(c)
        # DD6 ideal nearest one-round front (including every endpoint).
        s0=np.array([math.isqrt(i) for i in n.tolist()],I)
        d6=2*(s0>>4)+1
        p6=(((64*d6*d6-n)<<19)+(d6*d6>>1))//(d6*d6)
        np.bitwise_or.at(dseen,((d6[take]>>1)&63,(p6[take]&1048575)>>3),(1<<(p6[take]&7)).astype(np.uint8))
        # M3 centered square, ties impossible
        ss=s0+(n-s0*s0>s0)
        rem=n-ss*ss
        assert np.all(np.abs(rem)<=ss)
        endpoint+=int((ss==2048).sum())
        # M5 C=2^18 with centered integer anchor
        v0=np.array([(math.isqrt((1<<38)//i)+1)>>1 for i in n.tolist()],I)
        T=((1<<36)+v0*v0//2)//(v0*v0)
        r=n-T;negative+=int((r<0).sum())
        rmin=min(rmin,int(r.min()));rmax=max(rmax,int(r.max()))
    xs=np.arange(1,256,dtype=I)
    ks,ds,ps,_,us,ys,rs=cr(xs)
    pairs=[]
    for i in range(len(xs)):
        for j in range(i):
            if (ds[i],ys[i])==(ds[j],ys[j]):
                pairs.append([j+1,i+1,int(ds[i]),int(ys[i]),int(rs[j]),int(rs[i])])
    good_masks=[m for m in range(1,8) if all(((a[-1]^a[-2])&m).bit_count()%2 for a in pairs)]
    hit_pairs=[a for a in pairs if a[-1]==a[-2]]
    witness={}
    for m,seen in [(7,Seen),(6,dseen)]:
        rows={}
        for i in range(m):
            tot=0
            for j in range(len(seen)):
                if j>>i&1:continue
                both=seen[j]&seen[j^(1<<i)]
                if both.any():
                    t=int(np.flatnonzero(both)[0]);bit=int(both[t])&-int(both[t])
                    p=sx(t*8+bit.bit_length()-1,26-m)
                    rows.setdefault(i,[j,j^(1<<i),p])
                    tot+=int(np.bitwise_count(both).sum())
            if i in rows:rows[i].append(tot)
        witness[m]=rows
        assert len(rows)==m
    mods=[127,125,121,119,113,109,107]
    assert all(math.gcd(a,b)==1 for a in mods for b in mods if a!=b)
    q=65/64
    t=math.sqrt(1/q)
    # exact M2 endpoint error at x=1 with q=65/64
    num=3*64+65 # denominator coefficient
    # 1/(3sqrt(q)) + 8sqrt(q)/(3(3+q)) = [1+3q]/[(3+q)sqrt(q)]
    rr=Fraction(8*(64+3*65),3*64+65)
    exact_fail=(rr*rr/65)<Fraction((1<<24)-1,1<<24)**2
    assert exact_fail
    assert len(set((a[2],a[3]) for a in k_seen))==1
    # Montgomery erased via temporary product heap: sign negatives in
    # truncated two's complement. Include variable explicit rem with sum output
    # and phase-safe cleanup by XOR (not a reversible odd mod inversion).
    from xag import Graph,pack,replay
    mp={}
    for w in [7,8,9,10,11]:
        g=Graph(2*w)
        rem=g.mul(g.ins[:w],g.ins[w:],w)
        neg=g.add([v^1 for v in rem],[0]*w,1)
        for a in range(0,1<<(w*2),32768):
            z=np.arange(a,min(1<<(w*2),a+32768))
            replay(g,[(z,2*w)],neg,(-z*(z>>w))&((1<<w)-1))
        mp[w]=g.budget(neg,w)
    data=dict(cut_tests=checklist,n=N,k_witness=k_seen,erase_v_witness=witness,distribution=hits,
        small_pairs=pairs,residue_parity_sufficient=good_masks,not_resolved=hit_pairs,
        dual_XAG=mp,centered_2048=endpoint,M5_C18_negative=negative,M5_C18_range=[rmin,rmax],
        CRT_product=math.prod(mods),CRT_bits=math.log2(math.prod(mods)),M2_Cayley_error=(t-1)**3/(3*t*t+1),M2_exact_fail=exact_fail)
    print(data)
    dump('cuts',data,[HERE/'inverse.py',HERE/'xag.py'])
if __name__=='__main__':test()
