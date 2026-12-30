# SPDX-License-Identifier: Apache-2.0
"""Feedback-denominator test. Certify the obstruction for a materialized copy
of the signed correction bits and independent in-place residual updates."""
from words import *
from angle_lp import full_fit,worst_rows
from time_span import sample,Lin,pack
def table(D,d,m,b,bias,mode,cap=None):
    e=(d<<(m+1))-2*(D>>(17-m))-1
    v=(D<<b)+bias;s=(D<0).astype(I);u=-s
    if cap is not None: cap.append((v,19+b))
    count=0
    for j in range(1,20):
        r=m+1-9+j-b
        if r<=0:t=e<<(-r)
        else:
            c=(e>>(r-1))&1
            if r>=2 and mode==1:c=np.where(s,c,(e>>(r-2))&1)
            if r>=2 and mode==2:c=np.where(s,(e>>(r-2))&1,c)
            t=(e>>r)+c
        v=v+(2*s-1)*t
        w=19-j+b
        y=((v+(1<<(w-1)))&((1<<w)-1))-(1<<(w-1))
        count+=int(np.sum(y!=v));v=y
        s=(v<0).astype(I);u=2*u+1-s
        if cap is not None:cap.append((v,w))
    return u,count
def rankcase(w,C):
    m,b,bias,mode=C
    x=sample(8192,1729);h=w[x-1]
    d=h['q'].astype(I)*2+1;D=h['D'].astype(I)
    rows=[];u,err=table(D,d,*C,cap=rows)
    def cols(v,N):return [pack((v>>j)&1) for j in range(N)]
    core=cols(d>>1,7)+cols(D>>(17-m),m+1)+cols(np.minimum(h['k'],7).astype(I),3)+[2**len(x)-1]
    a=[];z=core
    for v,n in rows:
        L=Lin(len(x));r=cols(v,n);a.append(z+r);z=z+[r[-1]]
    def rk(a):
        s=Lin(len(x))
        for t in a:s.add(t)
        return len(s.b)
    pair=[]
    for f,r in zip(a,a[1:]):
        p,q,t=rk(f),rk(r),rk(f+r);pair.append([t-p,t-q])
    return dict(params=C,witnesses=len(x),key_digest=digest(x.tobytes()),row_gains=pair,lb=sum(map(sum,pair)),Q=3+7+19+b+m+1,wraps=err)
def fit(w,C):
    ww=np.empty(N,U);lo=1<<40;hi=-(1<<40);err=0
    for x in chunks(65536):
        h=w[x-1];d=2*h['q'].astype(I)+1;D=h['D'].astype(I)
        u,f=table(D,d,*C);err+=f
        y,r=main(h['q'].astype(I),u)
        raw=observable(y,h['k'].astype(I))
        k=np.minimum(h['k'],7).astype(I)
        ww[x-1]=(raw&-2)|((y^k^(k>>1))&1)
        lo=min(lo,int(u.min()));hi=max(hi,int(u.max()))
    t=refs()
    z=(ww<<28)+(w['oct'].astype(U)<<61)
    e=(z-t[:,0]).view(I);tol=t[:,1].view(I)
    start=np.unique(np.r_[np.arange(255),worst_rows(tol-e,350),worst_rows(tol+e,350)])
    q=full_fit(ww,e,tol,33,start)
    return dict(params=C,range_U=(lo,hi),wraps=err,fit=q,price=price(q['min_margin'],33,1))
def run():
    w=get()
    a=[]
    for m in range(6,13):
        for b in (1,2,3,4,5):
            r=rankcase(w,(m,b,1<<b,0));a.append(r)
            if m in (8,9,10) and b in (1,2,3):print(m,b,r['lb'],r['Q'])
    items=[]
    for c in [(10,3,8,2),(11,2,3,2),(10,1,1,2),(8,3,8,0),(9,2,3,2)]:
        try:
            r=fit(w,c);print(c,r['fit']['min_margin'],r['price'],flush=True)
            items.append(r)
        except Exception as e:
            print(c,'fit error',repr(e),flush=True)
    write('fused_bounds',dict(ranks=a,polished=items,base_fixed_except_DIV2_HO=1458.25-243.5-125.75))
if __name__=='__main__':run()
