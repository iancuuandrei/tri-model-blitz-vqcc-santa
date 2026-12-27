# SPDX-License-Identifier: Apache-2.0
"""Derive linear arithmetic constraints from integer phase windows on every x."""
from sieve import *
from decode import config,coefficients
from lift import packed
from scipy.optimize import milp,LinearConstraint,Bounds
import time
def windows(name):
    sp=config('analysis/plan'+name+'.json')
    a=sp['angles']
    ch=Chart(*sp['s'])
    ch.code(sp['code'])
    H,terms,bias=coefficients(sp)
    L=sp['L'];m=sp['s'][0]
    A=ch.p*2>>L
    idx=A+len(H)//2
    assert H.min()>=0
    shifts=range(-12,13,2)
    arr=np.zeros((len(H),len(shifts)),np.int64)
    dd=np.array(a['delta'],dtype=np.int64)
    tab=(dd.reshape(3,11)@((np.arange(2048,dtype=i64)[:,None]>>np.arange(11))&1).T)
    for i,shift in enumerate(shifts):
        ch.prepare(H+shift,L,mode=sp['mode'])
        x=ch.mask
        err=ch.err+a['bias']+tab[0,x&2047]+tab[1,x>>11&2047]+tab[2,x>>22&2047]
        sl=ch.tol-abs(err)
        sl[(ch.y<1<<25)|(ch.y>=1<<26)|(ch.u>=1<<(26-m))|(ch.u< -(1<<(26-m)))]=-10**13
        if not shift:assert sl.min()==a['margin']
        arr[:,i]=2**48
        np.minimum.at(arr[:,i],idx,sl)
        print(name,shift,np.count_nonzero(arr[:,i]<0),flush=True)
    np.savez('tmp/win'+name+'.npz',H=H,gaps=arr,shifts=list(shifts))

def problem(name,g,margin=1):
    sp=config('analysis/plan'+name+'.json')
    m,cr=sp['s'][:2]
    with np.load('tmp/win'+name+'.npz') as f:
        h,w,shifts=map(f.__getitem__,('H','gaps','shifts'))
    i=len(shifts)//2
    lo=h.copy();hi=h.copy()
    for j in range(1,i+1):
        lo-=2*(w[:,i-j:i]>=margin).all(axis=1)
        hi+=2*(w[:,i+1:i+j+1]>=margin).all(axis=1)
    lo=np.maximum(lo,0)
    hi=np.minimum(hi,(1<<sp['pred'][-1][0]['B'])-1)
    hi[w[:,i]==2**48]=h[w[:,i]==2**48]+12
    lo=(lo&~1)<<g
    hi=((hi|1)<<g)+(1<<g)-1
    # Keep the stage's compression on the entire interval, including unused quotients.
    L=sp['L'];b=27-m-L
    t=np.arange(-(1<<(b-1)),1<<(b-1),dtype=np.int64)
    for a,z in sp['pred']:
        if a['A']!=L:continue
        # Bound approximation by a few units outside occupied slices.
    return sp,t,lo,hi,h

def reduce(name,g,margin=1,max_seconds=50,model=0):
    sp,t,l,h,Y=problem(name,g,margin)
    m,cr=sp['s'][:2]
    L=sp['L'];b=27-m-L
    n=L+g+1
    base={int(i):int(k)*2.**(g-sp['g']) for i,k in sp['terms'].items()}
    # Optimize rounding and sparse coefficients. One binary per alternative
    # coefficient, plus a shared constant and column occupancies.
    names=[];choices=[]
    for j,k in base.items():
        w=int(round(abs(k)))
        opt=[v for v in range(max(0,w-2),w+3) if abs(v-abs(k))<=1.51]
        if model==1 and k==int(k) and abs(k)>=2:opt=[int(abs(k))]
        if model==2 and k==int(k):opt=[int(abs(k))]
        choices.append([v*(1 if k>0 else -1) for v in opt]);names.append(j)
    X=np.stack([(np.bitwise_count((t&i).astype(np.uint32))&1).astype(float) for i in names],axis=1)
    start=time.monotonic()
    def digits(z):
        a=[]
        for i in range(n):
            d=(z&1)*(1 if z%4==1 else -1)
            a.append(abs(d));z=(z-d)//2
        return np.array(a)
    F=[];baseval=np.zeros(len(Y));ds=np.zeros(n)
    cv=[];num=[]
    for i,opts in enumerate(choices):
        idx=[]
        d=opts[0]
        baseval+=X[:,i]*d
        ds+=digits(d)
        for k in opts[1:]:
            idx.append(len(F))
            F.append(X[:,i]*(k-d));cv.append(digits(k)-digits(d))
        num.append(idx)
    if not F:return
    F=np.array(F).T;cv=np.array(cv).T
    # center coefficients and normalize the bias term
    bias0=round(sp['bias']*2.**(g-sp['g']))
    Lb=l-baseval-bias0;Ub=h-baseval-bias0
    K=F.shape[1];N=K+1+n
    Aeq=[];rhs=[]
    for idx in num:
        if len(idx)>1:
            row=np.zeros(N);row[idx]=1
            Aeq.append(row);rhs.append(1)
    for j in range(n):
        row=np.zeros(N);row[:K]=cv[j]
        row[K+1:K+1+j]=-1;row[K+1+j]=-2
        Aeq.append(row);rhs.append(-ds[j])
    cn=LinearConstraint(np.array(Aeq),-np.inf,rhs)
    cost=np.r_[cv.T@np.ones(n)*.002,0,[max(.1,n-j-1) for j in range(n)]]
    rng=np.random.default_rng(42)
    # Start with a sparse mix of tight and random cells.
    idx=set(rng.choice(len(Y),min(128,len(Y)),replace=False))
    idx.update(np.argsort(Ub-Lb)[:350])
    print('start',name,g,model,'k',K,'base',ds,'tight',np.sum(Ub-Lb<4),flush=True)
    for it in range(35):
        j=np.array(sorted(idx));A=np.zeros((len(j),N))
        A[:,:K]=F[j];A[:,K]=1
        rem=max_seconds-(time.monotonic()-start)
        if rem<.01:return
        r=milp(cost,integrality=np.ones(N),bounds=Bounds([0]*K+[-128]+[0]*n,[1]*K+[128]+[128]*n),
            constraints=[cn,LinearConstraint(A,Lb[j],Ub[j])],options=dict(time_limit=min(rem,25),mip_rel_gap=.015,threads=1))
        if r.x is None:
            print('stop',it,r.message,flush=True)
            return
        z=np.rint(r.x).astype(i64)
        output=F@z[:K]+z[K]
        bad=abs(np.minimum(output-Lb,np.minimum(Ub-output,0)))
        count=np.count_nonzero(bad)
        print(name,g,model,it,int(r.fun),count,flush=True)
        if not count:
            sp.update(g=g,bias=bias0+int(z[K]),terms={i:q[0] if not ix or z[ix].sum()==0 else q[int(z[ix].argmax())+1] for i,q,ix in zip(names,choices,num)})
            sp['terms']={i:v for i,v in sp['terms'].items() if v}
            sp['reduction']=dict(margin=margin,g=g,model=model)
            Path(f'analysis/red{name}g{g}_{model}.json').write_text(json.dumps(sp,indent=2))
            return True
        idx.update(np.argsort(bad)[-min(count,160):].tolist())

if __name__=='__main__':
    for name in sys.argv[1:]:
        if not Path('tmp/win'+name+'.npz').exists():windows(name)
        for model in [2,1,0]:
            if reduce(name,0,model=model):break
        reduce(name,1,model=1)
        reduce(name,1,model=0)
