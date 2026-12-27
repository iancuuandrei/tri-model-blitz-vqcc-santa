# SPDX-License-Identifier: Apache-2.0
"""Adapted from #46 refit.py. Fit the actual cold-start grid at buffered targets."""
from pathlib import Path
import os,sys,json,time,math,hashlib
import numpy as np
from scipy.optimize import linear_sum_assignment
RDIR=Path(os.environ.get('DF_VERIFY','D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos'))
sys.path.insert(0,str(RDIR/'scoreinfra'))
N=76
i,j=np.tril_indices(N)
scale=np.sqrt(1.+(i!=j))
def reference_data():
    import reference
    from dfthc_math import symmetric_from_lower
    inp=reference.load_reference(reference.check_fcidump())
    p=reference.load_fixed_shifts()
    s=symmetric_from_lower(p['Hsym_lower'],N).astype(float)
    beta=float(p['H1_I'])-.5*np.trace(s)
    g=inp['tei'][i[:,None],j[:,None],i[None,:],j[None,:]]
    g[:,i==j]+=s[i,j,None]*.5
    g[i==j,:]+=s[i,j]*.5
    g*=scale[:,None];g*=scale
    h=inp['h1_thc']-inp['electrons']*.5*s+beta*np.eye(N)
    base=reference.UPPER_ENERGY-inp['ecore']+inp['electrons']*beta
    return g,h,base

def decode(z):
    w=z['angle_words']; x=np.zeros((len(w),N));x[:,0]=1.
    for a,(p,c) in zip(w.T,z['tree_edges']):
        t=np.pi*a/(1<<(int(z.get('brot',7))-1))
        x[:,c]=np.sin(t)*x[:,p];x[:,p]*=np.cos(t)
    return x

def stack(w,h):return np.concatenate([w,h[:,None,:]],axis=1)
def dot(a,b):return float(a.ravel()@b.ravel())
class Metric:
    def __init__(self,z,ref):
        g,self.H,self.base=ref
        x=decode(z); self.v=x[:N]
        self.u=x[N:]/np.linalg.norm(x[N:],axis=1,keepdims=True)
        self.x0=stack(z['W'],z['H2_I'])
        r,b,c=z['W'].shape
        self.r,self.b=r,b
        p=self.u[:,i]*self.u[:,j]*scale
        self.K=((self.u@self.u.T)**2).reshape(r,b,r,b).transpose(0,2,1,3).copy()
        # Anchor the residual in packed symmetric coordinates once. This
        # removes cancellation between the large reference and model norms.
        q=(z['W'].transpose(0,2,1)@p.reshape(r,b,-1)).reshape(r*c,-1)
        res=q.T@q-g
        self.m0=dot(res,res)
        self.lin=((p@res).reshape(r,b,-1)@p.reshape(r,b,-1).transpose(0,2,1))
        self.ww=z['W']@z['W'].transpose(0,2,1)
        self.match=None;self.null=None
    def eval(self,x,eps=0.,grad=True):
        w=x[:,:-1];t=x[:,-1]-w.sum(1)
        d=w@w.transpose(0,2,1)-self.ww
        e=(self.K@d@self.K.swapaxes(2,3)).sum(1)
        e2=np.sqrt(self.m0+dot(d,e+2*self.lin))
        y=(w@t[:,:,None]).reshape(-1)
        h=self.H-(self.u.T*y)@self.u
        values,V=np.linalg.eigh((h+h.T)*.5)
        ids=linear_sum_assignment(-abs(self.v@V))[1]
        if self.match is None:
            self.match=ids
            M=abs(self.v@V); self.rivals=[]
            for a,b in enumerate(ids):
                alt=M.copy();alt[a,b]=-1
                runner=linear_sum_assignment(-alt)[1]
                if (M[np.arange(N),ids]-M[np.arange(N),runner]).sum()<1.e-4 and not any(np.array_equal(runner,p) for p in self.rivals):
                    self.rivals.append(runner)
            u=np.argmin(abs(values))
            if abs(values[u])<1e-6:self.null=u
        same=bool(np.all(ids==self.match))
        diff=[];dDelta=[]
        for other in self.rivals:
            W=self.v@V
            rr=np.arange(N)
            diff.append(float((abs(W[rr,self.match])-abs(W[rr,other])).sum()))
            if grad:
                dW=np.zeros_like(W)
                dW[rr,self.match]=np.sign(W[rr,self.match])
                dW[rr,other]-=np.sign(W[rr,other])
                denomin=values[None,:]-values[:,None]
                np.fill_diagonal(denomin,np.inf)
                A=(W.T@dW)/denomin
                dDelta.append(V@((A+A.T)*.5)@V.T)
        residual=(self.v.T*values[ids])@self.v-h
        e1=np.linalg.norm(residual)
        gap=self.base-2*np.minimum(values,0).sum()+.5*dot(t,t)
        one=abs(x).sum(1)
        l1=abs(values).sum()
        def score(a):return np.sqrt(gap*(2*l1+.5*dot(a,a)-gap))
        exact=score(one)
        if eps:
            soft=np.sqrt(x*x+eps*eps)
            one=soft.sum(1)-eps*soft.shape[1]
        obj=score(one)
        info=dict(e1=float(e1),e2=float(e2),gap=float(gap),exact=float(exact),same=same,
                  min_eigen=float(values[np.argmin(abs(values))]),zeros=int((x==0).sum()),margins=diff)
        f=np.array([e1,e2,gap]+([values[self.null]] if self.null is not None else [])+diff)
        if not grad:return obj,f,info
        def pull(D,offset=0):
            a=-((self.u@D)*self.u).sum(1).reshape(self.r,self.b)
            r=(a[:,None,:]@w)[:,0]+offset
            return stack(a[:,:,None]*t[:,None,:]-r[:,None,:],r)
        def spec(d):return (V*d)@V.T
        s=np.sign(values)
        if self.null is not None:s[self.null]=0.
        ev_grad=((self.v@residual)*self.v).sum(1)
        j1=pull((spec(ev_grad[np.argsort(ids)])-residual)/e1)
        j2=stack(2*((e+self.lin)@w)/e2,np.zeros_like(t))
        j3=pull(spec(s-1),t)
        J=[j1,j2,j3]
        if self.null is not None:J.append(pull(np.outer(V[:,self.null],V[:,self.null])))
        J.extend(pull(dH) for dH in dDelta)
        k=gap/(2*obj)*one[:,None,:]
        grad=k*(x/soft if eps else np.sign(x))+(gap/obj)*pull(spec(s))
        return obj,f,info,np.array(J).reshape(len(J),-1),grad.ravel(),np.broadcast_to(k,x.shape).ravel()

def linfit(J,r):return J.T@np.linalg.solve(J@J.T,r)
def tune(m,stages,stem):
    tic=time.monotonic(); x=m.x0.copy()
    o,f,initial,*_=m.eval(x);print('origin',initial,'held',m.null,flush=True)
    # Interior slack is deliberately wider than evaluation roundoff.
    tgt=np.array([min(initial['e1'],.019932),.019937,3.914901]+([0.] if m.null is not None else [])+[1.e-4]*len(m.rivals))
    def retract(x,J,orth=None):
        for n in range(12):
            _,f,inf=m.eval(x,0,False)
            if not inf['same'] or not np.isfinite(f).all():return None
            if np.max(abs(f-tgt))<1e-10:return x
            if np.max(abs(f-tgt))>.015:return None
            x=x-linfit(J,f-tgt).reshape(x.shape)
            if orth is not None and np.any(x.ravel()*orth<0):return None
        return None
    for _ in range(25):
        o,f,inf,J,g,k=m.eval(x)
        if np.max(abs(f-tgt))<1e-10:break
        ratio=min(1.,.0004/np.max(abs(f-tgt)))
        shift=linfit(J,(f-tgt)*ratio)
        for t in range(12):
            y=x-shift.reshape(x.shape)
            if m.eval(y,0,False)[2]['same']:break
            shift*=.5
        assert m.eval(y,0,False)[2]['same']
        x=y
    assert np.max(abs(f-tgt))<1e-10 and inf['same'],inf
    print('restored',inf,flush=True)
    trace=[]; best=(inf['exact'],x.copy(),inf)
    for eps,count in stages:
        hist=[];prev=None;misses=0
        for it in range(count):
            o,f,inf,J,g,k=m.eval(x,eps)
            flat=x.ravel();orth=None
            if not eps:
                nz=flat!=0
                A=J*nz
                raw=g-J.T@np.linalg.solve(A@A.T,A@g)
                active=nz|(abs(raw)>k)
                orth=np.where(nz,np.sign(flat),-np.sign(raw)*active)
                g=np.where(nz,g,(g+k*orth)*active)
                J=J*active
            else:active=True
            red=g-linfit(J,J@g)
            if prev:
                s=flat-prev[0];y=red-prev[1];r=s@y
                if r>1e-20:hist=(hist+[(s,y,1/r)])[-18:]
            q=red.copy();alpha=[]
            for s,y,inv in reversed(hist):
                a=(s@q)*inv;alpha.append(a);q-=y*a
            if hist:
                s,y,_=hist[-1]; q*=(s@y)/(y@y)
            else:q*=3e-5/max(abs(red))
            for (s,y,inv),a in zip(hist,reversed(alpha)):q+=s*(a-(y@q)*inv)
            if not eps:q*=active&(q*red>0)
            q-=linfit(J,J@q)
            for tr in range(24):
                y=flat-q*2.**(-tr);A=J
                if not eps:
                    y[orth*y<=0]=0.; A=J*(y!=0)
                c=retract(y.reshape(x.shape),A,orth)
                if c is None:continue
                val,_,item=m.eval(c,eps,False)
                if val<o-1e-5*abs(g@(c.ravel()-flat)):break
            else:
                hist=[];prev=None;misses+=1
                if misses==2:break
                continue
            misses=0;prev=(flat,red);x=c
            trace.append(dict(step=it,epsilon=eps,backtracks=tr,**item))
            if item['exact']<best[0]:best=(item['exact'],x.copy(),item)
            if it%25==0:print(eps,it,best[0],item['exact'],item['zeros'],tr,round(time.monotonic()-tic,2),flush=True)
        np.savez(stem+'.weights.npz',W=best[1][:,:-1].copy(),H2_I=best[1][:,-1].copy())
        Path(stem+'.trace.json').write_text(json.dumps(dict(initial=initial,stages=stages,assignment=m.match.tolist(),best=best[2],history=trace),indent=1))
    print('best',best[2],len(trace),flush=True)
    return best
if __name__=='__main__':
    with np.load('reference.npz',allow_pickle=False) as f:
        ref=f['v'],f['a'],float(f['g0'])
    for arg in sys.argv[1:]:
        src,dest,steps=arg.split(':')
        data=dict(np.load(src+'.npz',allow_pickle=False))
        m=Metric(data,ref)
        n=int(steps)
        stages=[(1.e-6,n),(2.e-7,n),(3.e-8,n),(0.,n*2)]
        exact,x,stats=tune(m,stages,dest)
        assert stats['same'] and max(stats['e1'],stats['e2'])<=.01995 and stats['gap']>3.914900
        data.update(W=x[:,:-1].copy(),H2_I=x[:,-1].copy())
        np.savez(dest+'.npz',**data)
