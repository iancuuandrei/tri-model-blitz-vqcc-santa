"""Independent non-Chien option. Verify a reciprocal-series contraction on all 36
weights. This is a fixed-width field model, not an emitted reversible decoder."""
from common import *
from wiremodel import GF2Field
from functools import reduce
from operator import xor
from random import Random
from contract import score
F=GF2Field(12)
mul=F.mul
powf=F.pow
def tr(x):
    y=0
    for _ in range(12):y^=x;x=mul(x,x)
    assert y in (0,1)
    return y
def ev(P,x):
    r=0
    for a in reversed(P):r=mul(r,x)^a
    return r
def prod(a,b,cap=5000):
    p=[0]*min(len(a)+len(b)-1,cap)
    for i,x in enumerate(a[:cap]):
        if not x:continue
        for j,y in enumerate(b[:cap-i]):
            if y:p[i+j]^=mul(x,y)
    return p
def square(p,cap):
    out=[0]*min(2*len(p)-1,cap)
    for i in range((len(out)+1)//2):out[2*i]=mul(p[i],p[i])
    return out
def chain(D,r,cap):
    w=[1]
    for _ in range(r):w=prod(D,square(w,cap),cap)
    return w
def dft(x,root):
    # 4095 = 3*3*5*7*13. In characteristic two the odd transform length is 1.
    n=len(x)
    if n==1:return x
    p=next(t for t in (3,5,7,13) if n%t==0)
    m=n//p
    layers=[dft(x[j::p],powf(root,p)) for j in range(p)]
    out=[]
    for i in range(n):
        v=0;z=powf(root,i)
        for j in reversed(range(p)):v=mul(z,v)^layers[j][i%m]
        out.append(v)
    return out
def bm(S):
    c=[1]+[0]*70;b=c[:];L=0;m=1;d0=1
    for j in range(70):
        d=S[j]
        for k in range(1,L+1):d^=mul(c[k],S[j-k])
        if not d:m+=1;continue
        tmp=c[:];f=mul(d,F.invert(d0))
        for k in range(m,len(c)):c[k]^=mul(f,b[k-m])
        if 2*L<=j:L=j+1-L;b=tmp;d0=d;m=1
        else:m+=1
    return c[:L+1]
def fixture(rng,k):
    pos=rng.sample(range(4095),k)
    val=[rng.randrange(1,4096) for _ in pos]
    S=[reduce(xor,(mul(v,powf(2,(i+1)*j)) for j,v in zip(pos,val)),0) for i in range(70)]
    D=bm(S);p=[1]
    for j in pos:p=prod(p,[1,powf(2,j)])
    assert p==D and len(p)==k+1
    N=prod(S,D,70)
    assert not any(N[k:])
    N=N[:35]
    M=[rng.randrange(4096) for _ in range(4095)]
    direct=reduce(xor,(tr(mul(v,M[j])) for j,v in zip(pos,val)),0)
    W=dft(M,F.invert(2))
    R=W[1:]+W[:1]
    assert all(ev(R,powf(2,j))==mul(M[j],F.invert(powf(2,j))) for j in pos)
    # Exact low/high Frobenius split. Weight k does not select the split.
    dpad=D+[0]*(36-len(D))
    rec=[]
    for r in (3,4):
        b=1<<r;h=4096//b
        A=chain(dpad,12-r,h)
        B=prod(N,chain(dpad,r,4096))
        assert len(A)==h and len(B)==35*b
        val0=0
        for j,y in enumerate(A):
            q=0
            for i,x in enumerate(B[:4095-j*b]):q^=mul(x,R[i+j*b])
            val0^=mul(q,powf(y,b))
        assert tr(val0)==direct
        rec.append(val0)
    assert rec[0]==rec[1]
    return [k,direct,rec[0]]
def count():
    bill={}
    # Explicit, deliberately favorable evaluation/interpolation product schedule.
    # A power at precision cap uses D times the sparse square of its predecessor;
    # either full interpolation (including truncated inputs) or a monomial
    # expansion can be used. Costs are for the unoptimized dense schedule.
    for r in range(1,7):
        b=1<<r;h=4096//b
        low=[35*(2**j-1)+1 for j in range(2,r+1)]
        # Reuse D^(2^r-1) as the start of the high branch. Truncate D and the
        # squared input before each high multiplication.
        high=[]
        for j in range(r+1,13-r):
            high.append(min(35,h-1)+min(70*(2**(j-1)-1),h-2)+1)
        n=sum(low)+sum(high)+35*b
        bill[b]=dict(A=h,B=35*b,banks=12*(35*b+h),low_product_lengths=low,
                     high_product_lengths=high,field_mult_forward=n,raw_forward_T=42*n,
                     optimistic_mask_bank_Q=24*min(h,35*b))
    return bill
def main():
    rng=Random(415201)
    fixtures=[fixture(rng,k) for k in range(36)]
    budget=count()
    assert min(v['banks'] for v in budget.values())==9504
    profiles=dict(BM_discrepancy_slots=sum(min(35,i) for i in range(70)),BM_update_slots=70*35,
                  gaussian_elimination_slots=sum(i*i for i in range(1,35)),
                  half_gcd_one_35x35_matrix_product_eval_slots=(2*35-1)*7,
                  reference_swap_floor=(73*12+16+1)*444)
    profiles['BM_mirrored_dense_T']=84*(profiles['BM_discrepancy_slots']+profiles['BM_update_slots'])
    dump('direct.json',dict(fixtures=fixtures,splits=budget,profiles=profiles))
    print('fixtures',len(fixtures),'signs',sum(i[1] for i in fixtures));print(budget);print(profiles)
if __name__=='__main__':main()
