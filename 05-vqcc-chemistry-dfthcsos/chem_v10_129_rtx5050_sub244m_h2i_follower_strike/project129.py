# SPDX-License-Identifier: Apache-2.0
from waves import *
import itertools
from functools import lru_cache
def prices(p,q,e,w,o):
    gu=Grid(p,q[N:],w,e)
    h2=cpu(stiffness(gu.q*STEP,gu.w,e,gu.u,gu.aux[0]))*.25
    H=p.chem.base-full(o.ravel()@cpu(gu.Y.reshape(-1,D)))
    V=co.decode(q[:N],e)
    E,ev,U,vals,idx=co.matched(H,V)
    _,amp=co.chart_gradient(q[:N],e,np.zeros_like(V))
    h1=(amp*vals[:,None])**2
    return np.maximum(np.vstack([.14*h1,h2]),1e-23)
def terms(x,h,cols):
    domain=np.arange(64,dtype=np.int16)
    z=np.zeros((len(x),64))
    for j in cols:
        now=x[:,j,None].astype('i2')&63
        d=(((domain^now)+32)%64-32)-((now+32)%64-32)
        z+=h[:,j,None]*d.astype(float)**2
    return z
def combine(a,b,orig):
    lut=np.arange(64)
    idx=lut[:,None]^lut
    f=np.empty_like(a)
    ix=np.empty_like(a,'u1')
    for s in range(0,len(a),96):
        v=a[s:s+96,:,None]+b[s:s+96][:,idx]
        f[s:s+96]=v.min(1)
        ix[s:s+96]=v.argmin(1)
    return f[np.arange(len(a))[:,None],orig[:,None]^lut],ix
def solve(z,k,rng):
    # For each of 16-row banks pick a common syndrome and the cheapest
    # quartet XOR completion for its three observable omitted coefficients.
    n=len(z)
    p=np.r_[1<<np.arange(k),rng.integers(1,1<<k,size=6-k)]
    lut=np.bitwise_xor.reduce(((np.arange(64)[:,None]>>np.arange(6))&1)*p,axis=1)
    Q=quad(n)
    cost=np.empty((n,1<<k));words=np.empty((n,1<<k),int)
    for t0 in range(1<<k):
        code=np.flatnonzero(lut==t0)
        L=len(code);mix=np.arange(L)[:,None]^np.arange(L)
        a=z[:,code]
        cost[:,t0]=a.min(1)
        words[:,t0]=code[a.argmin(1)]
        first=a[Q[:,0],:,None]+a[Q[:,1]][:,mix]
        second=a[Q[:,2],:,None]+a[Q[:,3]][:,mix]
        both=first.min(1)+second.min(1)
        pick=both.argmin(1)
        r=np.arange(len(Q))
        u=first.argmin(1)[r,pick];v=second.argmin(1)[r,pick]
        cost[Q,t0]=both.min(1)[:,None]/4
        words[Q,t0]=code[np.stack((u,u^pick,v,v^pick),1)]
    chosen=np.add.reduceat(cost,np.arange(0,n,16),axis=0).argmin(1)[np.arange(n)//16]
    out=words[np.arange(n),chosen]
    return z[np.arange(n),out].sum(),out
def shift(v):return (v^((v&32)<<1)).astype('u1')
def project(q,h,j,spec,rank,seed,l10=False):
    # Cut the transition graph at j and shift both components by their
    # own lane XOR. Every earlier edge delta survives byte-for-byte.
    a,b=j-1,j
    while a in spec:a-=1
    while b+1 in spec:b+=1
    rng=np.random.default_rng(seed)
    q=q.copy()
    idx=np.arange(len(q))
    states={0:(0.,[])}
    for k in range(5):
        left=range(a*5+k,j*5,5)
        right=range(j*5+k,(b+1)*5,5)
        orig=(q[:,j*5+k]^q[:,j*5+k-5])&63
        z,f=combine(terms(q,h,left),terms(q,h,right),orig)
        if l10:
            # XOR even and odd coefficient residues onto the cheapest
            # dyad of the final quartet. A fixed pivot preserves rank.
            I=np.arange(len(q)//16*16).reshape(-1,16)
            out=orig.copy()
            for u in (0,1):
                syn=np.bitwise_xor.reduce(orig[I[:,u::2]],1)
                cols=I[:,[6+u,14+u]]
                best=cols[:,1]  # identical pivot across lanes is required for rank preservation
                out[best]^=syn
            options={0:(z[idx,out].sum(),out)}
        else:
            options={l:min((solve(z,l,rng) for _ in range(2)),key=lambda t:t[0]) for l in range(2,5)}
        nxt={}
        for count,(cost,hist) in states.items():
            for l,(v,res) in options.items():
                if count+l in nxt and nxt[count+l][0]<=cost+v:continue
                dx=orig^res
                u=f[idx,dx]
                nxt[count+l]=(float(cost+v),hist+[(left,right,shift(u),shift(u^dx))])
        states=nxt
    loss,hist=states[0 if l10 else 30-rank]
    for x,y,u,v in hist:
        q[:,x]^=u[:,None]
        q[:,y]^=v[:,None]
    return q,loss
def relock(p,name,q,e,w,spec,steps=9):
    locked=mask(spec)
    if len(w)==11:locked[:5]=True
    if locked.all():return q,w
    guard(t)
    off0=off(q[N:]).astype(int)
    sol=Lock(p,e,co.decode(q[N:],e),w,beta=5e-7)
    sol.active[:,gpu(locked,t.bool)]=False
    sol.x=sol.join(gpu(((q[N:].astype(int)+64)%128-64)*STEP),gpu(w))
    theta,w0=sol.split(sol.x)
    u,aux=sol.chart.forward(theta)
    sol.guide=stiffness(theta,w0,e,u,aux[0])*.012*sol.active
    sol.solve(steps)
    sol.polish(1,10)
    n=int(sol.active.sum());total=sol.nu-n
    for j,c in enumerate([n//3,2*n//3,n]):
        guard(t)
        sol.lock(total+c,j+1)
        sol.solve(max(4,steps//2))
    th,w=sol.state()
    signed=(np.rint(th/STEP).astype(int)-off0+64)%128-64
    q[N:]=((signed.clip(-32,31)+off0)%128).astype('u1')
    log('relock',name=name,active=n,lm=sol.lm,iters=sol.it,**stats())
    del sol,u,aux,theta,w0
    flush()
    return q,w
def wave(p,base,name,spec,l12,j,rank=16,l10=False,seed=129):
    guard(t)
    q,e,w,o=source(base)
    h=prices(p,q,e,w,o)
    orig=q
    q,price=project(q,h,j,spec,rank,seed+j,l10)
    spec=dict(spec);spec[j]=rank
    l12=set(l12)|{j}
    assert np.array_equal(off(q),off(orig))
    rr=audit(q,spec,l12)
    if l10:
        z=q[:,j*5:j*5+5]^q[:,j*5-5:j*5]
        for m in (14,15):
            banks=np.arange(0,len(q)-m,16)
            ids=banks[:,None]+[i for i in range(16) if i&m==i]
            assert not np.bitwise_xor.reduce(z[ids],axis=1).any()
    pre=metrics(p,q,e,w,o)
    log('projection',name=name,base=base,j=j,rank=rank,L=10 if l10 else 12,estimate=price,changes=int(np.sum(q!=orig)),**pre)
    q,w=relock(p,name,q,e,w,spec)
    q,w=gridrun(p,q,e,w,spec,name,2,len(w)==11)
    assert np.array_equal(off(q),off(orig))
    audit(q,spec,l12)
    # Conditional W refit even when the last free pair has just locked.
    w=covariance(co.decode(q[N:],e).reshape(*w.shape[:2],N),w,w.shape[-1],p.target,4)
    w,o=co.gap_retract(p.chem,co.tensor(co.decode(q[N:],e),w),w,o)
    m=metrics(p,q,e,w,o)
    it=150 if m['e2_mHa']<20.6 else 42 if m['e2_mHa']<25 else 12
    return refine(p,name,q,e,w,o,spec,l12,it,6.e-7,.01984)
def track1(p):
    for j in (4,5,7,8,2,6,9):
        name='a'+str(j)
        if j>=10:name+='L10'
        if (ROOT/'runs'/(name+'.npz')).exists():continue
        wave(p,'fixed',name,spec100,{10,12,14},j,l10=j>=10)
        flush()

