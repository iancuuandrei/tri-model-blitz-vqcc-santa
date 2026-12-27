"""Two different ledgers: a reversible MCX fallback and a speculative carry model."""
from replay import ROOT,ho
from math import *
import json,itertools
def mc(n,q):
    # Dirty ladder if enough work, otherwise four calls via one dirty splitter.
    if n<2:return 0
    if n==2:return 1
    if 2*n-1<=q:return 4*(n-2)
    assert n+2<=q
    h=(n+1)//2
    return 2*(mc(h,q)+mc(n+1-h,q))
def inc(n,c,q):
    return sum(mc(c+i,q) for i in range(n))
def constant(x,n,c,q):
    return sum(inc(n-j,c,q) for j in range(n) if (x>>j)&1)
def tripler(w):
    # bit 0 affine; interior two products; final one. Signed extension via final bit.
    for sign in [0,1]:
        for t in range(3):
            x=sign;a=t&1;b=t>>1
            y=x^a;lo=b^(x&y);hi=x^(lo&y)
            assert y+2*lo+4*hi==t+3*x
            last=b^(x&a)
            assert y+2*last-4*x==t-3*x
    return 2*(w-2)+1
def sparse_cube(n,b,q):
    # All T, clipped outside the used range of address values, low carry from 0.
    total=0;limit=1<<(n-b-1)
    for i in range(-limit,limit):
        c=ho(i,b)
        if not -128<=c<=127:continue # choose H=-128+parity off care set
        total+=constant((c+128-(i&1))//2,b+1,n-b,q)
    total+=inc(n-b,1,q)
    # undo the +128 constant explicitly before centered head
    total+=inc(n+1-7,0,q)
    return total
def bill(name):
    data=json.loads((ROOT/(name+'.json')).read_text())
    kw=data['kw'];m=kw['m'];e=kw.get('e',2);f2=kw['f2'];mix='split' in kw
    h=9-m;l=h+e+13;B=l+6;top=l-m-2;sh=11-h;P=top+sh+2
    s=14 if m==6 else 12;L=s+m;Q=max(34,4+m+max(B,P+f2,L+4))
    K=3<<25
    def grid():
        for i in range(1<<m):
            if mix and i>=64 and i&1:continue
            yield 2*((1<<m)+i)+1+int(mix and i>=64)
    def trial(i,n):
        # fixed head code, and individual nonoverlapping low bits with a guard
        j=l-1-i;pc=min(i+1,e+1);C=0
        for d in grid():
            for z in range(1<<pc):
                ctr=(d-(1<<e))<<(h+13)
                t=26-5-j
                if i<=e:
                    ctr+=((z&~1)+1)<<(j+1)
                    raw=2*ctr+((2*(z&1)-1)<<j)
                else:
                    ctr+=z<<(h+13)
                    raw=2*ctr
                v=(raw+(1<<(t-1)))>>t
                C+=constant(v,n,m+pc,Q)
        if i>e:
            # 3+2b_i = 1 + 2(1-b_i) + 4b_i. Negative shifts below -1 vanish.
            for bit,a in [(j,0),(j+1,1),(j+2,1)]+[(l+1-jj,1) for jj in range(e+1,i)]:
                if bit>=t-1:C+=inc(n-max(0,bit-t),a,Q)
        return C
    def div(kind,replay=False):
        a,b,fr=(top,sh,f2) if kind==2 else (s-1,m,1)
        cost=0
        for t in range(a,-b-1,-1):
            n=fr if replay else m+3+t+fr
            j=-fr-t
            # d bits, with even d realized by affine frame on upper branch.
            for u in range(m+2):
                k=u-j
                if k>=0:cost+=inc(n-k,int(0<u<m+1 or (u==0 and mix)),Q)
            if j>0:
                if j<=2:cost+=inc(n,1,Q)
                elif kind==2:cost+=2*inc(n,2,Q)
                else:cost+=inc(n,1,Q)
        return cost
    def head():
        return sum(constant((K>>s)-((K+((d<<s)>>1))//(d<<s))*d,m+3,m,Q) for d in grid())
    def terminal():
        # One HMR of the prefix sign. Its wire hosts all 36 phase masks.
        # restore sign from (d,g), pay the HMR sign on it. Two directions per mask.
        topcost=0;recover=0
        for d in grid():
            M=(K+((d<<s)>>1))//(d<<s)
            for g in range(4):
                sig=int((2*g-3+8*M)*(d<<s)>8*K)
                if sig:recover+=mc(m+2,Q)
                for k in range(11):
                    high=((M-sig)<<(L+k))&((1<<36)-1)
                    topcost+=high.bit_count()*mc(m+6,Q)
        return 2*(11*L*mc(5,Q)+topcost)+recover
    merge=0
    if mix:
        for i in range(64,128):
            v=257+2*i;D=258+2*(i&~1)
            merge+=constant(v*v-D*D,16-4,7,Q)
        merge+=1
    front=94.25+(70 if m==6 else 88 if Q>=35 else 88.5)
    tr=tripler(22-m+int(mix))
    proof=dict(front=front,merge=2*merge,tripler=2*tr,root3=2*sum(trial(i,B-i-1) for i in range(l)),
        root_low=sum(trial(i,5) for i in range(l)),div2=2*div(2),div_low=div(2,True),
        ho=2*sparse_cube(P,kw['cut'],Q),head=2*head(),main=2*div(3),terminal=terminal())
    # optimistic carry-cell model. Not a circuit, not a lower bound
    cr=[]
    for i in range(l):
        r=h+e-1-i
        t=5+min(2*r,h+1+r)
        cr.append(B-1-i-max(0,t)-1-int(t>=0))
    d2=(top+1+f2)*(m+1)+sum(m+2-j for j in range(1,sh-f2+1))
    main=(s+1)*(m+1)+sum(m+2-j for j in range(1,m))
    optimistic=dict(front=front,merge=0 if not mix else 18,tripler=2*tr,
        root3=2*sum(cr),div2=2*d2,main=2*main,terminal=126)
    # Sensitivity: a single ideal fused correction add + a cheaply generated
    # table (not obtained); real prefix and reverse tax anchored to #38/#44.
    stress=dict(optimistic)
    stress.update(terminal=168,head=83.75,root_and_div_low_and_reverse=32.5+10.5+40,
                  ho=2*(P-1)+(96 if m==6 else (48 if mix else 24)))
    def score(p,q=Q):return q*(sum(p.values())+data['charge'])
    opt=sum(optimistic.values())
    return dict(Q=Q,proof=proof,proof_products=sum(proof.values()),proof_score=score(proof),
        cr_cells=cr,partial_model=optimistic,partial_products=opt,partial_score=score(optimistic),
        stress_model=stress,stress_products=sum(stress.values()),stress_score=score(stress),
        residual_budget={goal:goal/Q-data['charge']-opt for goal in (48000,52000,55000)},
        toffoli_limits={goal:goal/Q-data['charge'] for goal in (48000,52000,55000)})
def rotation():
    x=1036000;n=3133452
    u=2**-24
    D=8*((1+u)/sqrt(x)-(1-u)/sqrt(n))+2**-57
    gap=max(8*((1+u)/sqrt(65)-(1-u)/sqrt(66)),1-8*(1-u)/sqrt(65)+8*(1+u)/sqrt(n))+2**-57
    assert n-x+1>2**21
    assert 126*2**14<n-x+1
    assert 9*(23*D+gap)<1
    assert 23*10*D+9*gap<1
    r=24
    return dict(width=D,gap=gap,large_case=23*10*D+9*gap,small_case=9*(23*D+gap),core=n-x+1,
                ratio_adjacent=(sqrt(n/(n-1))-1)/(sqrt(n/(n-1))+1)/u,
                floor_charge=r*(5.3+.56*log2(r*(1<<64)/(pi*621138291)))/4)
if __name__=='__main__':
    r={n:bill(n) for n in ('f13','f13mix','narrow7')}
    r['rotation']=rotation()
    print(json.dumps(r,indent=2))
    (ROOT/'ledger.json').write_text(json.dumps(r,indent=2)+'\n')