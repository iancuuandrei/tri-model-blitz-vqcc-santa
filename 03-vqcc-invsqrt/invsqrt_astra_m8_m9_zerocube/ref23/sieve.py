# SPDX-License-Identifier: Apache-2.0
"""Full constraint separation for the dyadic rotation lattice."""
from model import *
import ctypes as C
from scipy.optimize import linprog,OptimizeWarning
import warnings,sys
warnings.filterwarnings('ignore',category=OptimizeWarning)
i64=np.int64
def ptr(a):
    assert a.flags['C_CONTIGUOUS']
    return C.c_void_p(a.ctypes.data)
@lru_cache(None)
def lib():
    f=C.CDLL(str(ROOT/'sieve.dll'))
    f.slack.restype=C.c_longlong
    return f
@lru_cache(None)
def reference():
    file=ROOT/'tmp/ref.npz'
    if not file.exists():
        t,l=ref(np.arange(1,N+1))
        np.savez(file,target=t,tol=l)
    with np.load(file) as s:return s['target'],s['tol']

class Chart:
 def __init__(self,m,cr,f1,f2,f,mo1=0,mo2=0):
    self.spec=[m,cr,f1,f2,f,mo1,mo2]
    self.m,self.cr,self.f=m,cr,f
    self.b=22-m+f
    self.p,self.d,self.k,self.u,self.y,self.r=np.empty((6,N),np.int32)
    self.mask,self.err=np.empty((2,N),i64)
    self.target,self.tol=reference()
    b1=self.b
    lib().make(m,cr,f1,b1,f2,self.b,mo1,mo2,ptr(self.p),ptr(self.d),ptr(self.k))
    self.orig=self.p[:255].copy()
    self.code([0,1,3,2])
 def code(self,code):
    self.p[:255]=self.orig^np.asarray(code)[self.k[:255]-7]
    self.codes=code
 def prepare(self,tab,L,a=27,mode=0):
    tab=np.asarray(tab,np.int32)
    self.err[:]=(-self.target).view(i64)
    self.L=L
    self.a=a;self.mode=mode
    self.tab=tab
    self.h=a-22-self.f
    assert self.h>=0 and len(tab)==1<<(self.b+self.h-L)
    lib().calc(self.m,a,mode,self.h,L,ptr(tab[len(tab)//2:]),*[ptr(q) for q in (self.p,self.d,self.k,self.u,self.y,self.r,self.mask,self.err)])
    self.bady=int(np.count_nonzero((self.y<1<<25)|(self.y>=1<<26)))
    self.range=[int(self.u.min()),int(self.u.max()),int(self.y.min()),int(self.y.max())]
 def analytic(self,L,off,par,a=27,mode=0,deg=5):
    t=np.arange(-(1<<(a-self.m-L-1)),1<<(a-self.m-L-1),dtype=np.int64)
    B=t<<L
    h=a-22-self.f
    v=ideal(B>>h,'CR' if self.cr else 'DD',a,self.f,L,deg,off,par)
    self.prepare(v-B,L,a,mode)
 def fit(self,nrot=33,orient=None,seed=(),stop=True,free=False):
    base=np.array([1<<(j+28) for j in range(26)]+[(1<<(j+54))-(1<<(j+28)) for j in range(7)],i64)
    drop=33-nrot
    fix=np.zeros(33,i64);fix[:drop]=-base[:drop]
    orient=orient or ([False]*33,False)
    signs,add=orient
    B=(int(add)<<61)-sum(int(w) for w,s in zip(base+fix,signs) if s)
    assert abs(B)<2**49
    shifts=np.arange(33,dtype=i64)
    q=np.arange(2048,dtype=i64)
    inp=((q[:,None]>>np.arange(11))&1)
    def separate(dd,bias):
        tbl=(dd.reshape(3,11)@inp.T)
        cuts=np.empty(256,i64)
        arg=C.c_int(-1)
        low=lib().slack(*map(ptr,[self.mask,self.err,self.tol,tbl]),C.c_longlong(int(bias)),ptr(cuts),len(cuts),C.byref(arg))
        return int(low),int(arg.value),cuts
    cut=set(np.linspace(0,N-1,151,dtype=int))|set(range(256))|set(seed)
    cut.update(separate(fix,B)[-1])
    for it in range(46):
        ix=np.array(sorted(cut),int)
        M=((self.mask[ix,None]>>shifts)&1)
        rhs=self.err[ix]+M@fix+B
        A=(M-np.array(signs))[:,drop:].astype(float)
        if free:A=np.column_stack([A,np.ones(len(A))])
        S=1<<27
        res=linprog(np.r_[np.zeros(A.shape[1]),-1.],A_ub=np.column_stack((np.vstack([A,-A]),np.ones(2*len(A)))),b_ub=np.r_[self.tol[ix]-rhs,self.tol[ix]+rhs]/S,bounds=(None,None),method='highs-ds',options=dict(threads=1,parallel=False,primal_feasibility_tolerance=1e-8,dual_feasibility_tolerance=1e-8))
        if not res.success:raise RuntimeError(res.message)
        upper=-res.fun*S
        r=dict(upper=upper,it=it+1,rows=len(A),nrot=nrot,range=self.range,bady=self.bady)
        if stop and upper< -1: return r,ix
        D=np.rint(res.x[:-1]*S).astype(i64)
        dd=fix.copy();dd[drop:]=D[:nrot]
        bias=B-sum(int(d) for d,s in zip(dd[drop:],signs[drop:]) if s)+(int(D[-1]) if free else 0)
        low,w,cuts=separate(dd,bias)
        if low>=upper-36:
            r.update(margin=low,worst=w+1,charge=charge(nrot,low),bias=bias,delta=dd.tolist(),angles=(base+dd).tolist(),mask=[bool(s) for s in signs],add_t=add,complement=False,codes=self.codes,all_checked=N)
            return r,ix
        old=len(cut);cut.update(cuts.tolist())
        assert len(cut)>old,(it,low,upper)
    raise RuntimeError('iterations')
 def opt(self,nrot=33,stop=True):
    free,ix=self.fit(nrot,free=True,stop=stop)
    if 'margin' not in free or free['margin']<=0:return free
    a=free['angles']
    g=free['bias']
    choices=[]
    for inv in [False,True]:
        for i in range(512):
            mask=[inv^bool(i>>j&1) and a[j]!=0 for j in range(33)]
            dif=abs(g-(int(inv)<<61)+sum(w for w,s in zip(a,mask) if s))
            choices.append((dif,mask,inv))
    best=None
    for ds,s,t in sorted(choices)[:3]+[(0,[False]*33,False)]:
        r,_=self.fit(nrot,(s,t),seed=ix)
        if 'margin' in r and (best is None or r['margin']>best['margin']):best=r
        if best and best['margin']>=free['upper']-32:break
    if not best:return dict(upper=free['upper'],unrealized=True)
    best['free_upper']=free['upper']
    return best
def charge(n,u):
    return n/4*(.56*math.log2(2**64*n/(math.pi*u))+5.3) if u>0 else None
def quick(r):
    return {k:r.get(k) for k in ['margin','upper','charge','free_upper','nrot','bady','range']}

def screen(m,cr):
    result=[]
    for f1,f2,f,mode in [(5+cr,2,4,0),(5,1,5,0),(5+cr,2,5,0),(5,1,4,0)]:
        ch=Chart(m,cr,f1,f2,f,mode,mode)
        for L in [7 if m==6 else 6]:
            for off in [-2,-1,-3,0,-4,-5]:
                ch.analytic(L,off,5-f)
                if ch.bady:continue
                print(ch.spec,'Lo',L,off,ch.range,flush=True)
                fits=[]
                for nr in [33,32,31]:
                    r=ch.opt(nr,False)
                    print(quick(r),flush=True);fits.append(r)
                result.append(dict(spec=ch.spec,L=L,off=off,par=5-f,fits=fits,C=[int(ch.tab.min()),int(ch.tab.max())]))
                Path(f'analysis/screen{m}{cr}.json').write_text(json.dumps(result,indent=2))
                break
        del ch
if __name__=='__main__':
    for job in sys.argv[1:]:screen(*map(int,job))

