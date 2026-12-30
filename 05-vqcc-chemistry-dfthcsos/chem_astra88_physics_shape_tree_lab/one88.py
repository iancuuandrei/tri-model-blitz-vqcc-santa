# SPDX-License-Identifier: Apache-2.0
"""One-body conditional solves, including permutations and integer moves."""
from geometry88 import *
from scipy.optimize import minimize
class One:
    def __init__(self,h,t,bits):
        self.h=h;self.ev,self.v=np.linalg.eigh(h);self.t=t
        self.delta=np.pi/(1<<(bits-1));self.bits=bits
        d=np.zeros(N,int);z=[]
        for a,b in t:
            z.append(d[a]);d[a]+=1;d[b]=d[a]
        self.levels=[(k,t[k,0],t[k,1]) for k in (np.flatnonzero(np.array(z)==l) for l in range(max(z)+1))]
    def match(self,u):
        order=linear_sum_assignment(-np.abs(u@self.v))[1]
        e=self.ev[order];res=(u.T*e)@u-self.h
        return float(np.linalg.norm(res)*1000),res,e,order
    def fw(self,th):
        a,b=np.cos(th),np.sin(th);u=np.zeros((len(a),N));u[:,0]=1
        amp=np.empty_like(th)
        for k,l,r in self.levels:
            amp[:,k]=u[:,l]
            u[:,r]=amp[:,k]*b[:,k];u[:,l]=amp[:,k]*a[:,k]
        return u,amp,a,b
    def reverse(self,d,amp,a,b):
        g=np.empty_like(amp)
        for k,l,r in self.levels[::-1]:
            g[:,k]=amp[:,k]*(a[:,k]*d[:,r]-b[:,k]*d[:,l])
            d[:,l]=a[:,k]*d[:,l]+b[:,k]*d[:,r]
        return g
    def evaluate(self,q):return self.match(decode(q,self.t,self.bits))[0]
    def shl(self,waves=22,inner=18,confidence=.38,printed=False):
        th=chart(self.v.T,self.t);locked=np.zeros_like(th,bool)
        def fg(y):
            u,amp,a,b=self.fw(th+sc*y.reshape(th.shape))
            _,res,e,_=self.match(u)
            d=self.reverse(2*e[:,None]*(u@res),amp,a,b)
            return .5*np.vdot(res,res),(sc*d).ravel()
        tr=[]
        for size in np.unique(np.rint(np.geomspace(105,th.size,waves)).astype(int)):
            u,amp,a,b=self.fw(th);er,res,e,_=self.match(u)
            stiff=np.abs(e[:,None]*amp)
            snap=self.delta*np.rint(th/self.delta)
            priority=stiff*(1.015-2*np.minimum(.5,abs(th-snap)/self.delta))**confidence
            priority[locked]=-1
            n=size-locked.sum();loc=np.argpartition(-priority.ravel(),n-1)[:n]
            locked.ravel()[loc]=True;th[locked]=snap[locked]
            if size<th.size:
                sc=np.where(locked,0.,1/np.maximum(stiff,1.e-4))
                r=minimize(fg,np.zeros(th.size),jac=True,method='L-BFGS-B',options=dict(maxiter=inner,ftol=1.e-15,gtol=1.e-9,maxcor=9,maxls=15))
                th+=sc*r.x.reshape(th.shape)
                tr.append((int(size),np.sqrt(2*r.fun)*1e3))
        return np.rint(th/self.delta).astype('i4')%(1<<self.bits),tr
    def polish(self,q,rounds=15,free=75,seed=88):
        # Rebuild exact alternative row vectors for all +/-1,+/-2 coordinates.
        # Compare residuals at the current assignment and re-solve matching after each sweep.
        q=np.array(q,'i4').copy();rng=np.random.default_rng(seed)
        u=decode(q,self.t,self.bits)
        best,err,e,order=self.match(u);log=[best]
        opts=np.repeat(np.eye(75,dtype='i4')[:free],4,axis=0)*np.tile([1,-1,2,-2],free)[:,None]
        for it in range(rounds):
            old=q.copy();oldval=best
            for i in rng.permutation(N):
                alts=(q[i]+opts)%(1<<self.bits)
                y=self.fw(alts*self.delta)[0]
                g=err-e[i]*np.outer(u[i],u[i])
                loss=e[i]*np.einsum('ij,ij->i',y@g,y)
                a=int(loss.argmin())
                if loss[a]<e[i]*(u[i]@g@u[i])-1.e-16:
                    err=g+e[i]*np.outer(y[a],y[a]);q[i]=alts[a];u[i]=y[a]
            best,err,e,order=self.match(u)
            if best>oldval+1.e-9:q=old;break
            log.append(best)
            if oldval-best<=1e-8:break
        return q,log
def spin(w,o,steps=250):
    # Orthogonal copy rotations leave both physical residuals and gap invariant.
    eye=np.eye(w.shape[2]);R=np.broadcast_to(eye,(len(w),*eye.shape)).copy()
    X=np.concatenate([w,(w.sum(1)+o)[:,None]],axis=1)
    def cost(z):return np.sum(np.sum(abs(z),axis=1)**2,axis=1)*.25
    f=cost(X);old=f.sum();lr=np.ones(len(w))*.002
    for i in range(steps):
        h=np.hypot(X,10**(-4-5*i/steps));g=X/h*h.sum(1,keepdims=True)
        s=X.transpose(0,2,1)@g
        T=(s-s.transpose(0,2,1))*lr[:,None,None]
        Z=np.linalg.solve(eye+T,eye-T)
        y=X@Z;c=cost(y);ok=c<f
        X[ok]=y[ok];R[ok]=R[ok]@Z[ok];f[ok]=c[ok]
        lr=np.where(ok,lr*1.35,lr*.52).clip(1.e-15,.05)
    return w@R,(o[:,None]@R)[:,0],old-f.sum()
def study():
    ref=reference();results={}
    for path in (f10(),base(42),base(37)):
        t,q,w,o=from_archive(path);c=w.shape[-1]
        h=hprime(decode(q[N:],t),w,o)
        np.save('hprime_'+path.stem+'.npy',h)
        rec={};results[path.stem]=rec
        model=One(h,t,7);orig=model.evaluate(q[:N])
        order=np.random.default_rng(882).permutation(N)
        rec['permutation']=dict(before=orig,after=model.evaluate(q[:N][order]),matched_sign_flip=model.match(-decode(q[:N][order],t))[0])
        free,log=model.polish(q[:N],rounds=18)
        rec['polish_original']=log
        locked,log=model.polish(q[:N],rounds=18,free=15);rec['prefix_only']=log
        if path==f10():
            wp,op,tax=spin(w,o,400)
            cand=q.copy();cand[:N]=free
            rec['polish_official']=metric(t,cand,w,o,7,ref)
            rec['rotate']=dict(tax=tax,official=metric(t,cand,wp,op,7,ref))
            np.savez('f10_free.npz',q=cand,w=wp,o=op,t=t)
            print('f10',rec,flush=True)
        dump('one_body.json',results)
        for bits in ([7] if path==f10() else [6,7]):
            cases=['native','stiffness','lowquant','tree79','sixbit'] if bits==6 else ['native','stiffness','lowquant']
            for name in cases:
                tr=t if name=='native' else np.load(TREE) if name=='tree79' else np.load('trees/sixbit.npy') if name=='sixbit' else np.load('optimal_'+name+'_tree.npy')
                model=One(h,tr,bits)
                start=words(model.v.T,tr,bits)
                direct=model.evaluate(start)
                x,trace=model.shl(22,16,.22)
                polished,seq=model.polish(x,rounds=11)
                key=name+'_'+str(bits)
                entry=dict(tree=name,bits=bits,raw=direct,shl=seq[0],waves=trace,polished=seq[-1],trace=seq)
                np.save('one_'+path.stem+'_'+key+'.npy',polished.astype('u1'))
                if bits==7 and name=='native':
                    cand=q.copy();cand[:N]=polished
                    entry['official']=metric(t,cand,w,o,7,ref)
                # A 6-bit 1-body screen holding exact seven-bit H' is a mixed-precision diagnostic.
                # The official reconstruction kernel takes ideal h, X=0 and non-shifted one-body inputs.
                x1=dm.h1_thc_reconstruction_error(decode(polished,tr,bits),h,np.zeros_like(h),0.,113,np.zeros((1,1)),np.zeros((1,1,N,N)))
                entry['kernel_mHa']=x1*1e3
                assert abs(x1*1e3-seq[-1])<1e-7
                rec[key]=entry;dump('one_body.json',results)
                print(path.stem,key,direct,seq[0],seq[-1],peak(),flush=True)
if __name__=='__main__':study()
