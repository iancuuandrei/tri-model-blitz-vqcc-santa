# SPDX-License-Identifier: Apache-2.0
from round_search import *
from prefix import solve
def taps(db):
    u=db['u'].astype(np.int64)
    k=np.minimum(7,db['k'].astype(np.int64))
    q=db['q'].astype(np.int64);d=2*q+1
    cols=[];keys=[]
    def add(key,val,lo,hi):
        for j in range(lo,hi):
            cols.append(((val>>j)&1).astype(np.uint8));keys.append((key,j))
    add('const',np.ones_like(u),0,1)
    add('seed',u,1,20);add('v',q,0,7);add('k',k,0,3)
    r=(1<<27)+u-3*d*(1<<17)
    add('init',r,17,23)
    for t in (16,15,14):
        s=(r>=0).astype(np.int64)
        add('orient'+str(t),r^(-s),14,15)
        r-=(2*s-1)*(d<<t)
        add('post'+str(t),r^(-s),t,23)
    for t in range(13,0,-1):
        r-=np.where(r<0,-d,d)*(1<<t)
        add('post'+str(t),r,t,t+10)
    return keys,np.array(cols).T.copy()
def pack(v):return int.from_bytes(np.packbits(v,bitorder='little'),'little')
def analyze(A,rhs):
    base={};null=[]
    for i,arr in enumerate(A.T):
        v=pack(arr);m=1<<i
        while v:
            h=v.bit_length()-1
            if h not in base:base[h]=(v,m);break
            w,r=base[h];v^=w;m^=r
        if not v:null.append(m)
    x=pack(rhs);s=0
    while x:
        h=x.bit_length()-1
        if h not in base:return len(base),None,null
        v,m=base[h];x^=v;s^=m
    return len(base),s,null

def fit(words,errs,tol,coef,allow=True,ids=None,mask=8589934562,forced=None):
    if ids is None:ids=np.arange(len(tol))
    bits=np.arange(33,dtype=np.int64)
    if mask==0:const=0
    else:const=(1<<33)-mask
    sign=(mask>>bits)&1
    n=len(tol)
    def score(i):return errs[i]+apply(words[i],coef['delta'])+coef['bias']
    v0=score(0);v1=score(1)
    better=(abs(v1)<abs(v0))
    if forced is not None:better=np.where(forced<0,better,forced)
    if not allow:better=np.zeros(n,dtype=np.int64)
    v=np.where(better,v1,v0);tol=tol.astype(np.int64)
    locked=(np.zeros(n,bool)if allow else np.ones(n,bool))
    if forced is not None:locked|=(forced>=0)
    w0,w1=words;e0,e1=errs
    y0=np.where(locked,better,v1<v0)
    y1=np.where(locked,better,v1>v0)
    ui=np.minimum(tol-np.where(y0,v1,v0),tol+np.where(y1,v1,v0))
    use=min(n-1,500)
    ix=np.argpartition(ui,use)[:use]
    for _ in range(24):
        wa=np.r_[np.where(y0[ix],w1[ix],w0[ix]),np.where(y1[ix],w1[ix],w0[ix])]
        A=((wa[:,None]>>bits)&1)-sign
        A[len(ix):]*=-1
        a=np.column_stack([A,np.ones(len(A))])
        b=np.r_[(tol[ix]-np.where(y0[ix],e1[ix],e0[ix]))/S-const,(tol[ix]+np.where(y1[ix],e1[ix],e0[ix]))/S+const]
        lp=linprog([0]*33+[-1],A_ub=a,b_ub=b,bounds=(None,None),options=dict(threads=1))
        if not lp.success:raise RuntimeError(lp.message)
        z=lp.x*S
        d=np.rint(z[:-1]).astype(np.int64);bias=int(const*S-d@sign)
        coef=dict(delta=d.tolist(),bias=bias,mask=mask)
        v0=score(0);v1=score(1)
        ui=np.minimum(tol-np.where(y0,v1,v0),tol+np.where(y1,v1,v0))
        if ui.min()>=z[-1]-30:break
        ix=np.union1d(ix,np.argpartition(ui,use)[:use])
    s=np.array([tol-abs(v0),tol-abs(v1)])
    real=np.max(s,axis=0);real[locked]=np.where(better,s[1],s[0])[locked]
    coef.update(margin=int(real.min()),bound=float(z[-1]),lp_support=(ids[ix[np.abs(lp.ineqlin.marginals.reshape(2,-1)).sum(0)>1e-8]]+1).tolist())
    return coef,s
def study():
    db=cache();slack=np.load(HERE/'slack.npy',mmap_mode='r')
    # Evaluate an overcomplete set of constraints at reduced cost for iteration.
    ids=np.flatnonzero((slack[:2].min(axis=0)<350000000)|(np.arange(N)<255))
    chunk=db[ids];pair=[columns(chunk,i)for i in [0,1]]
    words=[t[0]for t in pair];errs=[t[1]for t in pair]
    base=config('root')
    coef,sc=fit(words,errs,chunk['tol'],base,ids=ids)
    print(len(ids),coef['margin'],coef['bound'],coef['bias'],coef['lp_support'],flush=True)
    forced=np.flatnonzero(sc.min(0)<coef['margin'])
    keys,A=taps(chunk[forced])
    print('taps',len(keys),'rank',analyze(A,sc[:,forced].argmax(0))[:2],len(forced),flush=True)
    print('constraints per budget',[(int(y),int((sc.min(0)<y).sum())) for y in (0,38e6,50e6,60e6,75e6,85e6,100e6,130e6)])
    for name in ['seed','v','k','init']:
        print(name,[k for k in keys if k[0]==name][:4])
    for seq in [slack[:2,ids],sc]:
        print('ranks',[(int(y),len(t),analyze(taps(chunk[t])[1],seq[:,t].argmax(0))[0]) for y in [0,38e6,45e6,50e6,70e6,90e6] for t in [np.flatnonzero(seq.min(0)<y)]])
    save('relaxed.json',coef)
if __name__=='__main__':study()
