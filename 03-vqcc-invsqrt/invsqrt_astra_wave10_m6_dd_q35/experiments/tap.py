# SPDX-License-Identifier: Apache-2.0
"""Single worker native screening. The Python compiler separately re-derives and verifies every selected fit."""
import ctypes as C,sys,json,math
from arithmetic import *
from angles import linprog
from polynomial_dd import *
from itertools import permutations
lib=C.CDLL(str(Path('tmp/screen.dll' if sys.platform=='win32' else 'tmp/screen.so').resolve()))
I=C.c_int;P=C.c_void_p
lib.dd.argtypes=[I]*7+[P]*3
lib.stage.argtypes=[I]*4+[P]*4+[I]*2+[P]
lib.cuts.argtypes=[I]+[P]*6+[I];lib.cuts.restype=C.c_int64
def ptr(*xs):
    for x in xs:
        assert x.flags.c_contiguous
        yield x.ctypes.data
def fit(w,tar,tol,k0=0,threshold=0):
    a=33-k0
    err=((w.astype(np.uint64)<<28)-tar).view(np.int64)
    if k0:err-=(w&1)<<28
    ids=np.arange(128,dtype=np.int32)
    gaps=np.zeros(128,dtype=np.int64)
    tab=np.zeros((3,2048),dtype=np.int64)
    ix=np.r_[np.arange(180),np.linspace(180,N-1,110,dtype=int)]
    bound=2**62
    for it in range(24):
        lo=lib.cuts(N,*ptr(w,err,tol,tab,gaps,ids),len(ids))
        if lo>=bound-32:fit.delta=delta.copy();return lo
        ix=np.unique(np.r_[ix,ids[gaps<bound-32]])
        A=((w[ix,None]>>np.arange(k0,33))&1)
        res=linprog(np.r_[np.zeros(a),-1.],A_ub=np.c_[np.r_[A,-A],np.ones(2*len(ix))],
          b_ub=np.r_[tol[ix]-err[ix],tol[ix]+err[ix]]/(1<<25),bounds=(None,None),method='highs-ds',options={'threads':1,'parallel':False})
        assert res.success
        bound=-res.fun*(1<<25)
        if bound<threshold:fit.delta=np.rint(res.x[:-1]*(1<<25)).astype(np.int64);return int(bound)
        delta=np.r_[np.zeros(k0),np.rint(res.x[:-1]*(1<<25))].astype(np.int64)
        for i in range(11):tab[:,1<<i:2<<i]=tab[:,:1<<i]+delta[i::11,None]
    return -1
def run(m,targets):
    k=np.empty(N,np.int8);d=np.empty(N,np.int16);p=np.empty(N,np.int32);w=np.empty(N,np.int64)
    if not Path('tmp/ref.npz').exists():
        target,tol=reference(np.arange(1,N+1))
        np.savez('tmp/ref.npz',target=target,tol=tol)
    with np.load('tmp/ref.npz') as data:target,tol=data['target'],data['tol']
    first=True
    for mode in targets:
        neg,rule,f1,f2,off2,cb,mainmode=mode
        lib.dd(N,m,neg,rule,f1,f2,off2,*ptr(k,d,p))
        print('front',m,mode,p.min(),p.max(),flush=True)
        for L,g in ([(8,1),(7,1)] if m==7 else [(7,1),(8,1)]):
            cfg=derive(m,L,g,cb)
            trials=[];tabs={}
            for off in range(-5*(1<<g),5*(1<<g)+1):
                H=values(dict(cfg,bias=cfg['bias']+off)).astype(np.int32)
                tabs[off]=H
                for rule3 in [mainmode]:
                    for pre in (0,1):
                        for code in permutations([1,2,3]):
                            c=sum(x<<(2*i) for i,x in enumerate(code))
                            if lib.stage(255,m,rule3,L,*ptr(k,d,p,H),c,pre,w.ctypes.data):continue
                            e=((w[:255].astype(np.uint64)<<28)-target[:255]).view(np.int64)
                            # Restrict the search to distinct, well centred words.
                            q=abs(e)/tol[:255]
                            tr=(float(q.max()+.55*(q**6).mean()**(1/6)),abs(off),off,rule3,-pre,c)
                            trials.append(tr)
            chosen=set();best=-1e30
            for merit,_,off,rule3,np0,c in sorted(trials):
                if off in chosen:continue
                if len(chosen)>=3:break
                chosen.add(off)
                pre=-np0
                H=tabs[off]
                if lib.stage(N,m,rule3,L,*ptr(k,d,p,H),c,pre,w.ctypes.data):continue
                v=fit(w,target,tol)
                best=max(best,v)
                if v>0:
                    row=dict(m=m,L=L,g=g,cb=cb,off=off,neg=neg,rule=rule,f1=f1,f2=f2,off2=off2,main=rule3,pre=pre,code=[0]+[(c>>(2*i))&3 for i in range(3)],margin=v)
                    print('SUCCESS',row,flush=True)
                    with open('tmp/choices%d.ndjson'%m,'a') as f:f.write(json.dumps(row)+'\n')
                    if v>16000000:break
            print('best',L,g,best,flush=True)
if __name__=='__main__':
    m=int(sys.argv[1]);f=8-m;cb=20-2*m
    run(m,[(neg,rule,5,f,off,cb,mainmode) for neg,rule,off in [(1,0,0),(0,9,0),(0,3,0),(0,4,0),(1,3,0),(0,0,0),(0,5,0)] for mainmode in [3,2,9]])
