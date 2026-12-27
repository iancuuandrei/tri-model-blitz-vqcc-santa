# SPDX-License-Identifier: Apache-2.0
"""Fast, exact integer separation oracle for the rotation LP."""
import ctypes as C
import sys, os, json, itertools, warnings
from searchfit import *
from scipy.optimize import OptimizeWarning
from scipy.optimize import linprog
from functools import lru_cache

lib=C.CDLL(str(TEMP/'screen.dll'))
lib.makewords.argtypes=[C.c_int]+[C.c_void_p]*4+[C.c_int]*2+[C.c_void_p]
lib.sep.argtypes=[C.c_int]+[C.c_void_p]*4+[C.c_int64]*2+[C.c_void_p]*3
def arr(*args):
    for x in args:
        assert x.flags.c_contiguous
        yield x.ctypes.data

class Chart:
    def __init__(self,tag):
        self.tag=tag
        self.k,self.q,self.p,self.tar,self.tol=data(tag)
        self.n=len(self.k)
        self.ids=np.zeros(self.n,np.int32)
        self.gaps=np.zeros(self.n,np.int64)
        self.w=np.empty(self.n,np.int64)
        self.raw=self.p[:255].copy()
    def prepare(self,h,codes,mode=3):
        self.p[:255]=self.raw^np.array(codes,dtype=np.int32)[self.k[:255]-7]
        h=np.ascontiguousarray(h,dtype=np.int32)
        shift=19-(len(h).bit_length()-1)
        assert len(h)<<shift==524288
        self.mode=mode
        self.wrap=lib.makewords(self.n,*arr(self.k,self.q,self.p,h),shift,mode,self.w.ctypes.data)
        self.codes=codes
        self.error=((self.w.astype(np.uint64)<<28)-self.tar).view(np.int64)
        if mode==2:self.error-=((self.w>>26)&127)<<28
        assert np.abs(self.error).max()<2**46, int(np.abs(self.error).max())
    def lp(self,drop=0,mask=None,seed=(),stop=True,limit=60):
        n=33-drop
        free=mask is None
        w=self.w>>drop if drop else self.w
        e=self.error.copy()
        if drop:e-=(self.w&1)<<28
        orig=[1<<(i+28) for i in range(33)]
        if self.mode==2:
            for j in range(7):orig[j+26]-=orig[j]
        orig=orig[drop:]
        m=np.zeros(n,np.int64) if free else np.array([mask>>i&1 for i in range(n)],np.int64)
        gross=sum(q for q,r in zip(orig,m) if r)
        bias=(1<<61 if gross>1<<60 else 0)-gross
        if not free:e+=bias
        trouble=self.tol-np.abs(e)
        cuts=set(range(256))|set(seed)|set(np.argpartition(trouble,280)[:280].tolist())
        cuts.update(np.linspace(0,self.n-1,190,dtype=int).tolist())
        low=np.zeros(2,np.int64)
        for step in range(limit):
            ix=np.array(sorted(cuts))
            a=((w[ix,None]>>np.arange(n))&1)-m
            if free:a=np.column_stack([a,np.ones(len(ix))])
            a=np.vstack([a,-a]);b=np.r_[self.tol[ix]-e[ix],self.tol[ix]+e[ix]]
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',category=OptimizeWarning)
                res=linprog(np.r_[np.zeros(a.shape[1]),-1.0],A_ub=np.column_stack([a,np.ones(len(a))]),
                        b_ub=b/2**26,bounds=(None,None),method='highs-ds',options={'threads':1,'parallel':False})
            assert res.success,res.message
            bound=-res.fun*2**26
            if stop and bound< -50:
                return dict(bound=bound,rejected=True,steps=step+1),ix
            d=np.rint(res.x[:-1]*2**26).astype(np.int64)
            dd=np.zeros(33,np.int64);dd[:n]=d[:n]
            table=np.zeros((3,2048),np.int64)
            for i in range(11):
                table[:,1<<i:2<<i]=table[:,:1<<i]+dd[i::11,None]
            b0=int(d[-1]) if free else -int(m@d)
            nbad=lib.sep(self.n,*arr(w,e,self.tol,table),b0,int(bound)-48,*arr(low,self.ids,self.gaps))
            if nbad==0:
                margin=int(low[0])
                return dict(rejected=margin<=0,charge=charge(n,margin),rotations=n,margin=margin,bound=bound,
                    steps=step+1,rows=len(ix),angles=[0]*drop+[int(q+r) for q,r in zip(orig,d)],
                    mask=[False]*drop+list(map(bool,m)),bias=bias+b0,free=free,add_t=gross>1<<60,mode=self.mode,
                    delta=[0]*drop+dd[:n].tolist(),worst_x=int(low[1]+1),codes=self.codes,tag=self.tag,wrap=self.wrap),ix
            bad=self.ids[:nbad]
            if nbad>125: bad=bad[np.argpartition(self.gaps[:nbad],124)[:125]]
            cuts.update(bad.tolist())
        raise RuntimeError('cut limit')

    def fit(self,drop=0):
        f,ix=self.lp(drop)
        if f['rejected']:return f
        ang=f['angles'][drop:]
        choices=[]
        for i in range(256):
            for m in (i,((1<<len(ang))-1)^i):
                gross=sum(q for j,q in enumerate(ang) if m>>j&1)
                diff=(1<<61 if gross>1<<60 else 0)-gross-f['bias']
                choices.append((abs(diff),m))
        best=None
        for _,mask in sorted(choices)[:3]:
            a,_=self.lp(drop,mask,ix)
            if a['rejected']:continue
            if best is None or a['margin']>best['margin']:best=a
            if best['margin']>=f['margin']-100:break
        return best or dict(rejected=True,free_margin=f['margin'])

def brief(r):
    return {k:v for k,v in r.items() if k not in ('angles','delta','mask')}

def run():
    for tag in sys.argv[1:]:
        chart=Chart(tag)
        if tag=='root':
            configs=[(8,13,4,-5),(9,13,4,-5)]
        else:
            configs=[(8,14,6,-2),(8,14,5,-2),(8,13,5,-4),(8,14,5,-1)]
        for cut,depth,clock,bias in configs:
            p=np.arange(-262144,262144,1<<(cut-1))
            h=corr(p,tag,'parity',cut,depth,clock,bias)
            for mode in ([2,1] if tag=='root' else [2]):
                for code in ((0,1,3,2),(0,1,2,3),(0,2,1,3)):
                    chart.prepare(h,code,mode)
                    print(tag,cut,depth,clock,bias,mode,code,'wrap',chart.wrap,flush=True)
                    if chart.wrap:break
                    res=chart.fit()
                    print(brief(res),flush=True)
                    if not res['rejected']:
                        fname=f'{tag}_{cut}_{depth}_{clock}_{bias}_{mode}'
                        (TEMP/(fname+'.json')).write_text(json.dumps(res,indent=2))
                        break
if __name__=='__main__':run()
