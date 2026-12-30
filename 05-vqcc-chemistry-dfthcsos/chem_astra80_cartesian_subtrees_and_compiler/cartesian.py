# SPDX-License-Identifier: Apache-2.0
"""Real FeMoCo block-coordinate fitting. Cartesian constraints are on absolute addresses."""
from common import *
from scipy.optimize import minimize
from synth import plant
import gc

def source(case):
    f=np.load('inputs/'+case+'.npz')
    w=f['w'];u=unit(f['u']);o=f['o']
    if case=='B28':
        v=u.reshape(28,63,N)
        # One exact zero-weight duplicate per rho; no change in X, LCU, offsets.
        u=np.concatenate([v,v[:,-1:]],1).reshape(-1,N)
        w=np.pad(w,((0,0),(0,1),(0,0)))
    return u,w,o,np.load('inputs/'+case+'_tree.npy')

def masks(tag):
    name=tag.removeprefix('T5_')
    if name=='T1':return [0]*20+[1]*55,6
    if name=='T2':return [0]*15+[1]*30+[2]*30,6
    if name=='T3':return [0]*10+[3]*30+[12]*35,6
    if name=='free':return [0]*75,6
    _,b,mask=name.split('_')
    return [0]*20+[int(mask)]*55,int(b)

def group_indices(n,mask):
    a=np.arange(76,n+76)
    return np.unique(a&~mask,return_inverse=True)[1]

def canonical(u,e):
    # Reverse Givens with signed pivot, giving angles in [-pi/2,pi/2).
    v=u.copy(); t=np.empty((len(v),75))
    for k in reversed(range(75)):
        p,c=e[k];x,y=v[:,p],v[:,c]
        a=(np.arctan2(y,x)+np.pi/2)%np.pi-np.pi/2
        t[:,k]=a;v[:,p]=x*np.cos(a)+y*np.sin(a)
    return t

def forward(t,e):
    c=np.cos(t);s=np.sin(t)
    v=np.zeros((len(t),76));v[:,0]=1
    amp=np.empty_like(t)
    for k,(i,j) in enumerate(e):
        amp[:,k]=x=v[:,i].copy()
        v[:,i]=x*c[:,k];v[:,j]=x*s[:,k]
    return v,(c,s,amp)
def backward(g,e,cache):
    c,s,amp=cache;z=np.empty_like(amp)
    for k in reversed(range(75)):
        i,j=e[k];x,y=g[:,i],g[:,j]
        z[:,k]=amp[:,k]*(c[:,k]*y-s[:,k]*x)
        g[:,i]=x*c[:,k]+y*s[:,k]
    return z

def physical_tree(e,M):
    # Weight collisions by exchange (pq|pq), normalized by Coulomb self integrals.
    aff=np.zeros((76,76)); aff[I,J]=aff[J,I]=np.abs(np.diag(M))/sc**2
    d=np.sqrt(np.maximum(np.diag(aff),1e-10));aff/=d[:,None]*d
    np.fill_diagonal(aff,0.)
    # Descendant co-membership, prioritizing last 55 rotations.
    S=support(e);K=(S.T*(np.where(np.arange(75)>=20,1.,.16)/S.sum(1)))@S
    np.fill_diagonal(K,0)
    perm=np.arange(N);old=float(np.sum(K*aff))
    for it in range(160):
        A=aff[np.ix_(perm,perm)]; P=K@A
        gain=P+P.T-np.diag(P)[:,None]-np.diag(P)[None,:]+2*K*A
        r,s=np.unravel_index(gain[1:,1:].argmax(),(75,75));r+=1;s+=1
        if gain[r,s]<1.e-10:break
        perm[r],perm[s]=perm[s],perm[r]
    new=float(np.sum(K*aff[np.ix_(perm,perm)]))
    assert new>old
    return perm[e],old,new

def assign_rows(u,w,e,tag):
    """Match stiff rows against flexible partners. Permute u and W identically inside each rho."""
    r,b,c=w.shape;ms,_=masks(tag)
    g=stiffness(u,w)[:,None]*(u**2@support(e).T)
    t=canonical(u,e);order=[]
    for h in range(r):
        start=h*b;ids=np.arange(start,start+b)
        costs=g[ids][:,np.asarray(ms)!=0].sum(1)
        if tag.endswith('T1') or tag.startswith('T4') and tag.endswith('_1') or tag.startswith('T5_T4') and tag.endswith('_1'):
            left=set(ids.tolist());a=[]
            if (76+start)%2: # lightly weighted row at a straddling boundary
                x=int(ids[costs.argmin()]);left.remove(x);a.append(x)
            sortedids=ids[np.argsort(-costs)]
            for i in sortedids:
                if i not in left:continue
                a.append(i);left.remove(i)
                if not left:break
                rem=np.array(sorted(left));x=g[i,20:];y=g[rem,20:]
                cost=((t[i,20:]-t[rem,20:])**2*x*y/(x+y+1.e-25)).sum(1)
                j=int(rem[cost.argmin()]);a.append(j);left.remove(j)
            order.extend(a)
        else:
            # Put high-stiffness rows on distinct diagonal cells of each 2x2 or 4x4.
            d=4 if tag.endswith('T3') or tag.endswith('_3') else 2
            addr=ids+76;prio=np.lexsort((addr//(d*d),(addr//d-addr%d)%d))
            a=ids.copy();a[prio]=ids[np.argsort(-costs)];order.extend(a)
    order=np.array(order);assert np.array_equal(np.sort(order),np.arange(len(u)))
    return u[order],w.reshape(-1,c)[order].reshape(w.shape),order

class Chart:
    def __init__(self,u,w,e,tag):
        self.tag=tag;self.e=e;ms,bt=masks(tag);self.masks=ms
        t=canonical(u,e);curv=stiffness(u,w)[:,None]*(u**2@support(e).T)+1.e-16
        assert np.max(abs(abs(np.sum(u*forward(t,e)[0],1))-1))<1e-10
        idx=np.empty_like(t,dtype=int);lo=np.full_like(t,-np.inf);hi=-lo
        offset=0
        for j,mask in enumerate(ms):
            group=group_indices(len(t),mask);ng=group.max()+1
            if mask and bt<6:
                # Choose a discrete signed coarse bin, optimize each row inside independently.
                width=1<<(6-bt);v=t[:,j]/step;price=curv[:,j]
                bins=np.arange(-32,32,width)
                err=np.stack([np.bincount(group,price*(v-v.clip(k,k+width-1))**2) for k in bins])
                start=bins[err.argmin(0)][group]
                lo[:,j]=step*start;hi[:,j]=step*(start+width-1)
                t[:,j]=np.clip(t[:,j],lo[:,j],hi[:,j])
                group=np.arange(len(t));ng=len(t)
            idx[:,j]=group+offset;offset+=ng
        self.id=idx;self.sz=offset
        self.lo=self.pull(lo)/self.pull(np.ones_like(lo))
        self.hi=self.pull(hi)/self.pull(np.ones_like(hi))
        self.x=(self.pull(t*curv)/self.pull(curv)).clip(self.lo,self.hi)
        self.bounded=bt<6
    def pull(self,z):return np.bincount(self.id.ravel(),z.ravel(),minlength=self.sz)
    def quant(self):
        # Canonicalize signed 6-bit endpoint while keeping ties.
        a=np.rint(self.x[self.id]/step).astype(np.int64)
        if not self.bounded:a=a.clip(-32,31)
        else:a=a.clip(-32,31)
        q=(a%128).astype('u1');ms,bt=masks(self.tag)
        for k,m in enumerate(ms):
            if m:
                g=group_indices(len(q),m);p=(q[:,k]&63)>>(6-bt)
                assert np.all(p==p[np.unique(g,return_index=True)[1]][g])
        return q

def exact_refit(u,w,M,sweeps=2):
    """For each rho solve min ||R-P^T W W^T P||_F over rank <= C, PSD, exactly on span(P)."""
    r,b,c=w.shape;w=w.copy();us=u.reshape(r,b,N)
    K=(u@u.T)**2;K=K.reshape(r,b,r,b).transpose(0,2,1,3)
    P=(us[:,:,I]*us[:,:,J]*sc).copy(order='C')
    proj=(P.reshape(-1,len(I))@M).reshape(P.shape)@P.transpose(0,2,1)
    del P
    for _ in range(sweeps):
        for h in range(r):
            a,V=np.linalg.eigh(K[h,h]);live=a>max(a)*1.e-11
            B=V[:,live]/np.sqrt(a[live])
            cross=K[h]@w;cross[h]=0
            X=cross.transpose(1,0,2).reshape(b,-1)
            L=B.T@(proj[h]-X@X.T)@B
            d,Z=np.linalg.eigh(.5*(L+L.T))
            new=B@(Z[:,-c:]*np.sqrt(d[-c:].clip(0)))
            if new.shape[1]<c:new=np.pad(new,((0,0),(0,c-new.shape[1])))
            # Orthogonal alignment to the old copy frame, invariant to physical error.
            l,_,rt=np.linalg.svd(new.T@K[h,h]@w[h])
            w[h]=new@(l@rt)
    return w

def loss(t,e,w,M,norm):
    u,tape=forward(t,e);r,b,c=w.shape
    y=tensor(u,w);Z=y@y.T;lin=y@M
    f=.25*(norm+np.vdot(Z,Z)-2*np.vdot(y,lin))
    gy=Z@y-lin;del lin
    gp=(w@gy.reshape(r,c,-1)).reshape(-1,len(I))
    gu=np.empty_like(u)
    for off in range(0,len(u),128):
        sl=slice(off,off+128);h=np.empty((len(u[sl]),N,N))
        h[:,I,J]=h[:,J,I]=gp[sl]/sc
        gu[sl]=2*(h@u[sl,:,None])[:,:,0]
    return f,backward(gu,e,tape)

def fit_angles(ch,w,M,norm,it):
    base=ch.x.copy();u,tape=forward(base[ch.id],ch.e)
    stiff=ch.pull(stiffness(u,w)[:,None]*tape[2]**2)
    scale=1./np.sqrt(stiff.clip(2.e-8))
    def fun(z):
        f,g=loss((base+scale*z)[ch.id],ch.e,w,M,norm)
        return f*1.e5,ch.pull(g)*scale*1.e5
    bnd=None
    if ch.bounded:
        from scipy.optimize import Bounds
        bnd=Bounds((ch.lo-base)/scale,(ch.hi-base)/scale)
    sol=minimize(fun,np.zeros_like(base),jac=True,method='L-BFGS-B',bounds=bnd,
        options=dict(maxiter=it,ftol=1.e-13,gtol=1.e-8,maxcor=8,maxls=15))
    ch.x=(base+scale*sol.x).clip(ch.lo,ch.hi)
    return int(sol.nit),int(sol.nfev),str(sol.message)

def checkpoint(case,tag,ch,w,o,order,num,calls,stage,meta):
    q=ch.quant();th=ch.x[ch.id];uc=forward(th,ch.e)[0]
    z='chem/'+case+'_'+tag+'_'+str(stage)
    np.savez(z+'.npz',tree=ch.e,w=w,o=o,t=th,q=q,order=order,nit=num,nfev=calls,params=ch.sz)
    save(z+'.json',dict(file=z+'.npz',case=case,tag=tag,stage=stage,nit=num,nfev=calls,params=ch.sz,
        peak=check(),sha=sha(z+'.npz'),**meta))
    print('saved',case,tag,stage,num,calls,time.strftime('%H:%M:%S'),flush=True)
def run(case,tag,steps):
    u,w,o,e=source(case);M=np.load('cache/M.npy',mmap_mode='r')
    meta={};norm=np.vdot(M,M)
    if tag.startswith('T5'):
        e,meta['cluster_initial'],meta['cluster_final']=physical_tree(e,M)
    u,w,order=assign_rows(u,w,e,tag)
    ch=Chart(u,w,e,tag);num=calls=0
    for stage,it in enumerate(steps,1):
        u=forward(ch.x[ch.id],e)[0]
        w=exact_refit(u,w,M,2)
        print('fit',case,tag,stage,it,time.strftime('%H:%M:%S'),flush=True)
        a,b,msg=fit_angles(ch,w,M,norm,it);num+=a;calls+=b;meta['stop']=msg
        checkpoint(case,tag,ch,w,o,order,num,calls,stage,meta)
        gc.collect()
if __name__=='__main__':
    cases=sys.argv[1].split(',');tags=sys.argv[2].split(',');steps=list(map(int,sys.argv[3].split(',')))
    for tag in tags:
        for case in cases:run(case,tag,steps)
    check()
