# SPDX-License-Identifier: Apache-2.0
"""Search calibration vertices and interval-constrained parity approximations."""
from seek import *
from router import observable
from scipy.optimize import milp,Bounds,LinearConstraint
def ideal(m,L):
    b=27-m-L
    t=np.arange(-(1<<(b-1)),1<<(b-1),dtype=np.int64)
    x=(t+.5)*(2.**(L-27))
    return ((1-2*x)**(-.5)-1-x)*2.**27,t&1

class Data:
    def __init__(self,m,neg,rule,f1,f2,off2):
        self.m=m
        self.k=np.empty(N,np.int8);self.d=np.empty(N,np.int16);self.p=np.empty(N,np.int32);self.w=np.empty(N,np.int64)
        with np.load('tmp/ref.npz') as data:self.target,self.tol=data['target'],data['tol']
        lib.dd(N,m,neg,rule,f1,f2,off2,*ptr(self.k,self.d,self.p))
        self.base=dict(m=m,neg=neg,rule=rule,f1=f1,f2=f2,off2=off2,main=9)
    def stage(self,H,n=N):
        return lib.stage(n,self.m,self.base['main'],self.L,*ptr(self.k,self.d,self.p,H),self.c,self.pre,self.w.ctypes.data)
    def trials(self,L,step=.5):
        self.L=L
        prec,par=ideal(self.m,L)
        trials=[];tabs={}
        for off in np.arange(-3,4.1,step):
            H=tabs[off]=((2*np.rint((prec+off-par)/2)+par).astype(np.int32))
            for pre in (0,1):
                for code in permutations([1,2,3]):
                    self.c=c=sum(x<<(2*i) for i,x in enumerate(code));self.pre=pre
                    if self.stage(H,255):continue
                    e=((self.w[:255].astype(np.uint64)<<28)-self.target[:255]).view(np.int64)
                    q=abs(e)/self.tol[:255]
                    trials.append((float(q.max()+.5*(q**6).mean()**(1/6)),abs(off),off,-pre,c))
        seen=set();best=-1e30
        for merit,_,off,u,c in sorted(trials):
            if (off,u) in seen:continue
            if len(seen)>=8:break
            seen.add((off,u));self.c=c;self.pre=-u
            H=tabs[off]
            if self.stage(H):continue
            v=fit(self.w,self.target,self.tol)
            code=[0]+[(c>>(2*i))&3 for i in range(3)]
            if v>best:print('ideal',self.base,L,off,code,-u,v,flush=True)
            best=max(v,best)
            if v>0:
                row=dict(self.base,L=L,pre=-u,code=code,off=float(off),margin=int(v))
                self.save(row,H,fit.delta)
                if v>60000000:break
    def save(self,row,H,z):
        key='tmp/env%d_%d_%d_%d_%d_%d_%d_%d'%(self.m,self.L,self.base['neg'],self.base['rule'],self.base['f2'],self.base['off2'],self.pre,self.c)
        if Path(key+'.npz').exists():
            with np.load(key+'.npz') as prev:
                if int(prev['margin'])>=row['margin']:return
        np.savez(key+'.npz',H=H,z=z,margin=row['margin'],row=json.dumps(row))
if __name__=='__main__':
    m=int(sys.argv[1]);f=8-m
    for neg,rule,f2,h in [(0,9,f,0),(1,0,f,0),(1,9,f,0),(0,9,f+1,0),(0,9,f,1<<(f-1))]:
        D=Data(m,neg,rule,5,f2,h)
        for L in ([8,7] if m==7 else [7,8]):D.trials(L)
