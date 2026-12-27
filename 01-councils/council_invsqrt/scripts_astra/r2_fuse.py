"""Exact integer phase and residual transport tests under directed coherence assumptions."""
import math
from r2_make import *
from fit import solve,scatter
MOD=1<<61
SPECS={1:(32,2,0),2:(31,3,1),3:(30,4,1),4:(30,6,1),5:(29,7,1)}
def trits(q,L):
    B=3**L
    n=(q+B//2)%B
    return [(n//3**j)%3-1 for j in range(L-1,-1,-1)]
def masks(Y,k,L,R,off):
    B=3**L;f=R-2*L
    w=Y<<k
    qt=w>>(f+L);rem=qt%B
    J=(qt+B//2)//B
    lift=(J+off)&7
    cm=((w>>L)&((1<<f)-1))<<(2*L)
    for j,d in enumerate(trits(rem,L)):
        bit=(w>>(L-1-j))&1
        fl=(d==0)&(bit!=0)
        cm|=((d<0)|fl).astype(np.int64)<<(2*j)
        cm|=((d>0)|fl).astype(np.int64)<<(2*j+1)
    return cm,lift,qt
def nominals(L,R):
    B=3**L; f=R-2*L
    vals=[]
    for j in range(1,L+1):
        a=(MOD+3**j//2)//3**j
        b=((MOD>>(f+j))+B//2)//B
        vals.extend([-a,a+b])
    vals.extend([((MOD>>(f-j))+B//2)//B for j in range(f)])
    return np.array(vals,np.int64)
def scale(tag,L):
    R,pn,ro=SPECS[L];m=int(tag[1])
    num,den=3**L,1<<pn
    if tag[0]=='a':num*=4;den*=3
    g=math.gcd(num,den)
    return num//g,den//g,m+R-L+pn-33+ro,ro
def adjust(tag,x,d,p,u,k,gray):
    # The low-P Gray map only acts on 63 rows, exactly where k is otherwise lost.
    if tag=='c7' or not gray or x[0]>63:return u
    mask=x<=63
    z=p[mask]^np.array([0,1,3,2],np.int64)[k[mask]-7]
    if tag[0]=='d': c=ddho(z,int(tag[1]))[0]
    else:c=center(z,bias=2,cut=11 if tag=='a6' else 12,mode=3)
    u=u.copy();u[mask]=2*z+c
    return u
def pack(u,tag,k,L,ps,quant,amp=0,raw_k=False):
    a,b,_,_=scale(tag,L)
    t=np.minimum(k,7);r=(t>>(3-ps)) if ps else 0
    if raw_k and ps:r=(k>>(3-ps))&((1<<ps)-1)
    base=(3<<25) if tag[0]=='a' else (1<<27)
    # h at bit zero in RPS1. h at bit one and l1 at zero in RPS2.
    val=((base+u)*a)<<amp
    den=b<<ps
    if quant=='even':
        # nearest multiple, ties even; literal ternary baseline if p=0
        return (np.rint(val.astype(float)/den).astype(np.int64)<<ps)+r
    if quant=='center':val-=r*b
    if quant=='down':return ((val//b)>>ps<<ps)+r
    return (((val+den//2)//den)<<ps)+r
def do_div(D,m,d,sh,f,rule,wrap,cts=None):
    raw=D<<f
    u=raw//(2*d)
    r=raw-(2*u+1)*d
    y=2*u+(r>=0)
    restore=np.zeros_like(r)
    for j in range(1,sh-f+1):
        s=(r<0).astype(np.int64)
        if j==1:s1=s
        if j==2:s2=s
        a=d>>(j-1)&1;b=d>>max(0,j-2)&1
        if rule=='n':v=s if j==1 else 1-s if j==2 else np.where(s==s1,a,b)
        elif rule=='v':v=s if j==1 else 1-s if j==2 else np.where(s==s2,b,a) if j<=4 else a|(s^s2^b) if j==5 else a
        elif rule=='a':v=s if j==1 else 1-s if j==2 else a
        else:v=a
        op=(d>>j)+v
        si=(1-2*s)*op
        r-=si;restore+=si
        lim=1<<(m+2-j)
        rr=((r+lim)&(2*lim-1))-lim
        if cts is not None:cts['wrap_events']+=int((r!=rr).sum())
        if wrap:r=rr
        y=y*2+(r>=0)
    if cts is not None:
        # exact t=0 sign after t=1 is [(D 2^f) mod 4d < 2d].
        neg=((raw//(2*d))&1)^1
        assert np.all(((neg^((y>>(sh-f+1))&1))==1))
        nlow=(r+restore+(1-2*neg)*d+2*d)&3
        assert np.all(nlow==(raw&3))
        passenger=r+restore+(d<<(f+1))
        for i in range(f+1):
            sn=1-((y>>(sh-i+1))&1)
            passenger+=(1-2*sn)*(d<<(f-i))
        assert np.all(((passenger>>f)&3)==(D&3))
    return y,r
def spec(tag,L,ps=0,f=0,rule='n',quant='even',wrap=True,gray=True):
    return dict(tag=tag,L=L,ps=ps,f=f,rule=rule,quant=quant,wrap=wrap,gray=gray)
def evaluate(tag,L,ps=0,f=0,rule='n',quant='even',wrap=True,gray=True,bias=0,late=False,speed=False,amp=0,raw_k=False,clip=0,extra=0,cyclic=False,b8=None):
    m=int(tag[1]);R,pn,_=SPECS[L];B=3**L
    a,b,sh,ro=scale(tag,L)
    sh-=amp
    inp=load(tag); truths=load('truth')
    mask=np.empty(N,np.int64);err=np.empty(N,np.int64)
    angles=nominals(L,R)
    cts=Counter();keys=[];K=(1<<27)*B>>pn
    K<<=amp
    first=26-2*m+amp;prefix=[] if speed else [first-1,first,first+1,first+2]
    for x in chunks():
        I=idx(x);z=inp[I];k=main_k(x,tag)
        d=z['d'].astype(np.int64)
        u=adjust(tag,x,d,z['p'].astype(np.int64),z['u'].astype(np.int64),k,gray)
        M=pack(u+bias,tag,k,L,ps,quant,amp,raw_k)
        if b8 is not None:
            assert tag=='c7' and L==2 and amp==1 and ps==1
            h=(k>=4).astype(np.int64)
            tweak=np.where(k>=7,b8[1],b8[0]) if isinstance(b8,list) else b8
            M=((((u+(1<<27))*9+tweak-4*h)//8)<<1)+h
        if extra:M+=extra<<ps
        if clip:
            DD=d<<clip;HH=(K+(DD>>1))//DD
            fix=M>=(HH+1)*DD
            cts['clip_count']+=int(fix.sum())
            M[fix]-=1<<ps
            assert np.all(abs(M-HH*DD)<DD)
        y,r=do_div(M,m,d,sh,f,rule,wrap,cts)
        Y=(y+ro)>>ro
        off=np.zeros_like(x)
        if tag=='c7' and x[0]==1:off[:3]=[6,4,3]
        if cyclic:
            from router import observable
            cm,lift,qt=masks(observable(Y,k),0,L,R,off)
        elif late:cm,lift,qt=masks(((y<<k)+ro)>>ro,0,L,R,off)
        else:cm,lift,qt=masks(Y,k,L,R,off)
        mask[I]=cm
        err[I]=scatter(cm,angles)+(lift<<61)-truths[I,0]
        cts['q_outside']+=int((qt>=B).sum());cts['lift_nonzero']+=int((lift!=0).sum())
        cts['lift_odd']+=int((lift&1).sum())
        cts['lift_bad_if_floor']+=int(np.sum(((qt//B+off)&7)!=lift))
        cts['absNmax']=max(cts['absNmax'],int(np.abs(M-K).max()))
        cts['ymax']=max(cts['ymax'],int(Y.max()))
        if x[0]==1:
            kk=np.minimum(k,7)&((1<<(3-ps))-1) if gray else ((k//8)*(1<<(3-ps))+(k&((1<<(3-ps))-1)))
            for i in range(255): keys.append((int(d[i]),int(M[i]),int(kk[i])))
        for h in prefix:
            D=d<<h;H=(K+(D>>1))//D;rr=M-H*D
            cts['illegal'+str(h)]+=int(np.sum(abs(rr)>=D))
            cts['headerr'+str(h)]+=int(np.sum((y>>(h+sh))!=H-(rr<0)))
            gg=(y>>(h+sh-2))&3
            cts['signerr'+str(h)]+=int(np.sum((((2*gg-3+8*H)*D)>8*K)!=(rr<0)))
    cts['small_alias']=len(keys)-len(set(keys))
    cts['max_tolerance_ratio_raw']=float(max(abs(err[i:i+BS]/truths[i:i+BS,1]).max() for i in range(0,N,BS)))
    del inp,z
    fitres=solve(mask,err,truths[:,1],R,bound=1e13)
    fitted=angles+np.array(fitres['adjust'],np.int64)
    tnum=sum(int(i%MOD==0 and i%(1<<62)!=0) for i in fitted)+int(cts['lift_odd']>0)
    nrot=sum(int(i%MOD!=0) for i in fitted)
    charge=price(nrot,fitres['fit']['margin'],tnum)
    # price the nominal partition without hiding the mandatory lift
    return dict(results=fitres,counts=dict(cts),angles=fitted.tolist(),rot=nrot,baseT=tnum,cost=charge,peak=peak())
def execute(label,cases):
    out={}
    for name,p in cases:
        row=evaluate(**p);row['config']=p
        out[name]=row
        c=row['counts'];r=row['results']
        print(name,'raw',r['raw']['bad'],'fit',r['fit']['bad'],'slack',r['fit']['margin'],'bound',round(r['numerical_bound']),'price',row['cost'],'wrap',c['wrap_events'],'alias',c['small_alias'],'peak',row['peak'],flush=True)
        save(label,out)
if __name__=='__main__':
    tests=[]
    for tag in ('d5','d6','d4'):
        for L in (2,3):
            tests.append((tag+'L'+str(L)+'ideal',spec(tag,L,wrap=False,gray=False)))
            tests.append((tag+'L'+str(L)+'physical',spec(tag,L,gray=False)))
    execute('neon',tests)
