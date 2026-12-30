# SPDX-License-Identifier: Apache-2.0
"""Continue #64 from its mathematical prescription only. Reimplement the integer
model in bounded chunks. No prior DLL, no altered reference or excluded x."""
from angle_lp import *
from cube_base import variant
from dlast import route
from itertools import product
from norm_root import SMALL_N
def signed(q,r,F,origin,negative=False):
    d=2*q+1
    v=r<<F;sig=(v<0).astype(I);ref=sig
    out=-sig if negative else sig-1;ov=0
    for j in range(1,19):
        sh=origin-j
        w=10+sh+F
        ext=0
        if sh>=1-F:a=d<<(sh+F)
        elif sh==-F:a=2*((d>>1)+sig)
        elif sh==-F-1:a=2*((d>>2)+((d>>1)&1))
        else:
            t=-F-sh
            if t==2:ext=ref^(q&1)
            a=(d>>t)+np.where(sig,(d>>(t-1))&1,(d>>(t-2))&1)
        v=v+ext+(2*sig-1)*a
        chk=M._wrap(v,w);ov+=np.count_nonzero(v!=chk);v=chk
        ref,sig=sig,(v<0).astype(I)
        out=2*out+(1-sig if negative else sig)
    return out,ov
def dd(dump=False):
    f=BASE/'scratch/dd64.bin'
    dt=np.dtype([('q','<i4'),('k','<i4'),('D','<i4'),('P','<i4'),('oct','<i1')])
    if not f.exists():
        a=f.with_suffix('.tmp');ov=[0,0];checks=0
        with a.open('wb') as out:
            for x in chunks(65536):
                xx=x.copy()
                if x[0]==1:xx[:3]=SMALL_N
                k,n,q,r=M.norm_root(xx)
                if x[0]==1:k[:3]=8
                D,z=signed(q,r,5,6);ov[0]+=z
                D^=np.maximum(k-7,0)
                P,z=signed(q,D,1,9,True);ov[1]+=z
                if x[0]==1:print('DD pre-special',list(zip(D[:6].tolist(),P[:6].tolist())))
                vals=np.empty(len(x),dtype=dt)
                for tag,arr in zip(dt.names,[q,k,D,P,offset(x)]):vals[tag]=arr
                vals.tofile(out)
                checks+=len(x)
        assert checks==N
        a.replace(f);write('dd64_source',dict(N=N,overflow=ov,sha256=sha(f),special='natural q,D for x=4 pending separate patch'))
    return np.memmap(f,mode='r',dtype=dt,shape=(N,))
def golden(diag=14,clk=5,sh=-4,carry=1):
    t=np.arange(-2048,2048,dtype=I)
    def z(i):return (t<0).astype(I) if i==1 else (~t>>(12-i))&1
    w=np.full_like(t,1<<(diag-2))
    for i in range(1,13):
        for j in range(i+1,13):
            if i+j<=diag:w-=(z(i)^z(j))<<(diag-i-j)
    if diag==15:w=(w+1)>>1
    u=sum((1-2*z(j))*(1<<(19-j))for j in range(1,clk+1))
    # Integer nearest-even scaled cubic + quartic.
    from fractions import Fraction
    def coeff(m):
        r=Fraction(int(m),1<<27)
        return round((1<<28)*(Fraction(5,3)*r**3+Fraction(35,12)*r**4))
    cub={m:coeff(m) for m in set(u)}
    e=w+np.array([cub[x] for x in u],I)+sh
    return 2*((3*e+carry)>>3)+(t&1)
def ideal_h(who):
    t=np.arange(-2048,2048,dtype=I);p=(t+.5)*128
    r=p/2**26
    a,b,c=(1.,1.,1.) if who=='cr' else (1.5,2.5,4.375)
    return np.rint(2**27*(a*r**2+b*r**3+c*r**4)).astype(I)
def turn(q,u,tail=7,fifth=0,bs=26,report=False):
    d=2*q+1;v=(1<<bs)+u
    h=v//(2*d);v-=(2*h+1)*d
    y=2*h+(v>=0)
    for j in range(1,tail+1):
        s=(v<0).astype(I)
        if j==2:ref=s
        a=(d>>(j-1))&1;b=(d>>max(0,j-2))&1
        if j==1:c=s
        elif j==2:c=1-s
        elif j in (3,4):c=np.where(s==ref,b,a)
        elif j==5 and fifth:c=a|(s^ref^b)
        elif j<7:c=a
        elif j==7:c=(d>>7)&1
        else:c=(d>>7)&1
        low=int(j==7 and tail==7)
        v-= (1-2*s)*(((d>>(j+low))+c)<<low)
        v=M._wrap(v,10-j)
        y=y*2+(v>=0)
    return y,v
def word(y,k,j,start):
    # j variable output bits. start=0 mode-4 cyclic low selector, 1 streamed, 2 zero padding.
    w=y<<k
    if start==2:return w.astype(U)
    for idx in range(10):w|=(((y>>((idx&~3)+((idx-k)&3)))&1)&(k>idx)).astype(I)<<idx
    for r in (0,1):
        p=(k+3-r)>>2
        for g in (1,2):
            col=4*g+r
            alt=((y>>((r-k)&3))&1) if g==1 else ((y>>(j-2))&1)
            w=np.where(p==3,(w&~(1<<col))|(alt<<col),w)
    w=w^((k>>1)&1)
    if start==1:
        f=np.minimum(k,7);w=(w&~1)|((y^f^(f>>1))&1)
    return w.astype(U)
def check_basis(w,h,tail=7,bs=26,start=0,fifth=0,bias=0,allow=False,free=False,name='',shifted=False):
    j=bs+tail-9 # 24 when 26+7, 25 when 27+7
    bits=j+8
    Z=np.empty(N,U);err=np.empty(N,I);lo=1<<40;hi=-(1<<40);bad=sign=0
    for x in chunks(65536):
        a=w[x-1];q=a['q'].astype(I);k=a['k'].astype(I);p=a['P'].astype(I)
        u=((2*p+h[(p>>7)+2048])>>(27-bs))+bias
        bad+=int(np.sum((u<-(1<<(bs-8)))|(u>=(1<<(bs-8)))))
        sign+=int(np.sum((u^p)<0));lo=min(lo,int(u.min()));hi=max(hi,int(u.max()))
        y,v=turn(q,u,tail,fifth,bs)
        W=word(y,k,j,start)
        if shifted:W=route(2*y,k).astype(U)>>1
        e=((W<<(61-bits))+(a['oct'].astype(U)<<61)-refs()[x-1,0]).view(I)
        Z[x-1]=W&((1<<bits)-1);err[x-1]=e
    details=dict(name=name,min_u=lo,max_u=hi,overflows=bad,sign_flips=sign,first_four=err[:4].tolist(),bits=bits,rows=N,postponed_x1_to_4=allow,free_offset=free)
    tol=refs()[:,1].view(I)
    if allow:tol=tol.copy();tol[:4]=1<<56;err[:4]=0;Z[:4]=0
    m=tol-np.abs(err)
    details.update(raw_failures=int((m<0).sum()),raw_min=int(m.min()))
    starter=np.unique(np.r_[np.arange(255),worst_rows(m,150),worst_rows(tol-err,100),worst_rows(tol+err,100)])
    fit=full_fit(Z,err,tol,bits,starter,free=free)
    details['fit']=fit
    if not fit['failures']:details['phase_price']=price(fit['min_margin'],bits)
    print(name,tail,start,bias,'bad',bad,sign,'raw',details['raw_failures'],'fit',fit['min_margin'],fit['failures'],'x=',fit['min_x'],'R',bits,flush=True)
    return details
def suite(k):
    w=get() if k=='cr' else dd()
    h=variant(6) if k=='cr' else golden()
    cfgs=[]
    if k=='cr':
        cfgs.append((h,7,27,1,0,False,'control'))
    for b in (-1,0,1):
        for a in (0,1,2):
            cfgs.append((h,7,26,a,b,k=='dd','short'))
    for a in (0,1,2):cfgs.append((h,8,26,a,0,k=='dd','extra'))
    for a in (0,1,2):cfgs.append((ideal_h(k),7,26,a,0,k=='dd','ideal'))
    if k=='dd':
        for a in (0,1):cfgs.append((h,7,27,a,0,True,'full'))
    results=[]
    for z,tail,bs,start,bias,allow,name in cfgs:
        label=f'{k}_{name}_{start}_{tail}_{bs}_{bias}'
        try:r=check_basis(w,z,tail,bs,start,0,bias,allow,name=label)
        except Exception as e:
            import traceback;traceback.print_exc()
            r=dict(name=label,error=str(e))
        results.append(r);check_rss()
    write('frontier64_'+k,dict(trials=results,label='Exhaustive numerical screens. DD rows defer x=1..4 and never count as a submission.'))
if __name__=='__main__':suite(sys.argv[1])
