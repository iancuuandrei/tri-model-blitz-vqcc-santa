# SPDX-License-Identifier: Apache-2.0
"""Piecewise-differentiable verifier objective on native CUDA and exact discrete refinement."""
import sys,json,time
from qat import *
from solve_sos import solve,select,signed
from metrics import pack,unpack,basis,buildX,assign,save_table,diagnose,write
from scipy.optimize import linear_sum_assignment
import torch as T
def dbl(a):return T.as_tensor(a,device='cuda',dtype=T.float64)
def decode_gpu(a):
    co,si=a.cos(),a.sin()
    u=T.ones_like(a[...,:1])
    for m in (1,2,4,8,16,32,64):
        l=min(n-m,m);p=u[...,:l]
        u=T.cat([p*co[...,m-1:m+l-1],u[...,l:],p*si[...,m-1:m+l-1]],-1)
    return u/T.linalg.vector_norm(u,dim=-1,keepdim=True)
class Physics:
    def __init__(self):
        f=np.load('reference.npz')
        self.V=dbl(f['v']);self.H=dbl(f['a']);self.g0=float(f['g0'])
        self.fac=dbl(fac);self.ind=gpu(i*n+j,T.long)
        lut=np.empty((n,n),np.int64);lut[i,j]=lut[j,i]=np.arange(len(i))
        self.ix=gpu(lut,T.long)
    def basis(self,u):
        return T.index_select((u.unsqueeze(-1)*u.unsqueeze(-2)).flatten(-2),-1,self.ind)*self.fac
    def unpack(self,y):return (y/self.fac)[self.ix]
    def features(self,u,w):
        return (w.mT@self.basis(u)).reshape(-1,len(i))
    def eval(self,theta,w,o,step=None):
        # The STE has the exact grid forward value and identity derivative.
        if step is not None:theta=theta+(T.round(theta/step)*step-theta).detach()
        rows=decode_gpu(theta)
        v=rows[:n];X=self.features(rows[n:].reshape(*w.shape[:2],n),w)
        H=self.H-self.unpack(o.flatten()@X)
        d,E=T.linalg.eigh(H)
        # Discrete Hungarian matching is constant locally off assignment boundaries.
        perm=linear_sum_assignment(-abs(cpu((v@E).detach())))[1]
        hrec=(v.T*d[gpu(perm,T.long)])@v
        e1=T.linalg.vector_norm(hrec-H)
        e2=T.linalg.vector_norm(T.addmm(self.V,X.T,X,beta=-1.))
        a=w.abs().sum(1)+(o+w.sum(1)).abs()
        lam=d.abs().sum()+.25*a.square().sum()
        gap=self.g0+(d.abs()-d).sum()+.5*o.square().sum()
        rad=gap*(2*lam-gap)
        le=rad.clamp_min(1.e-25).sqrt()
        return T.stack([e1,e2,lam,gap,le,d.relu().sum(),.5*(a.square()-o.square()).sum()])
    def fixed_bound(self,u):
        # Orthogonal projection in packed pair space. Every feasible Gram
        # on these words is in the image of X -> QQ' X QQ'.
        p=self.basis(dbl(u)).reshape(-1,len(i))
        Q,R=T.linalg.qr(p.T,mode='reduced')
        qv=Q.T@self.V
        t1=self.V-Q@qv
        t2=qv-(qv@Q)@Q.T
        low=(t1.square().sum()+t2.square().sum()).sqrt()
        return dict(lower=float(low),orthogonality=float(T.linalg.norm(Q.T@Q-T.eye(len(p),device='cuda',dtype=Q.dtype))),leakage=float(T.linalg.norm(p-(p@Q)@Q.T)),min_abs_pivot=float(R.diagonal().abs().min()))
def reweight(p,u,w,o,v,mu):
    # Closed-form ridge QP in offset and per-row weight corrections.
    # Solve min ||X' do + Z' dy - residual||^2 + mu||do||^2 + 20mu||dy||^2
    # and take the smallest-norm W update with dW o = dy.
    z=p.basis(u).reshape(-1,len(i))
    x=p.features(u,w)
    h=p.H-p.unpack(o.flatten()@x)
    d,E=T.linalg.eigh(h)
    perm=linear_sum_assignment(-abs(cpu(v@E)))[1]
    diff=h-(v.T*d[gpu(perm,T.long)])@v
    target=T.index_select(diff.flatten(),0,p.ind)*p.fac
    # Use the exact orthogonal decomposition dy' Z and restrict updates to W o.
    Wz=w@o[...,None];unit=o/o.square().sum(-1,True).clamp(min=1e-12)
    G=T.cat([x,z/np.sqrt(20.)])
    M=G@G.T;M.diagonal().add_(mu)
    delta=T.linalg.solve(M,G@target)
    no=o+delta[:o.numel()].reshape_as(o)
    scale=no/no.square().sum(-1,True).clamp(min=1e-12)
    nw=w+(delta[o.numel():].reshape(*w.shape[:2],1)/np.sqrt(20.))*scale[:,None,:]
    return nw,no
def loss(m):
    e1,e2,lam,gap,le,pos,slack=m.unbind()
    # Both errors and normalization participate at every iteration.
    gapdef=(gap-3.914922)
    return (.25*e2.square()+.025*e1.square()+.000003*le+
        .0000004*(2*pos+slack)+.0001*gapdef.square()+.025*T.relu(-gapdef).square())
def train_case(p,name,bits,steps=28):
    a=np.load(name+'.npz');w=a['w'].astype(float);words=a['words'].reshape(-1,75).astype(np.int64)
    step=np.pi/2**(bits-1)
    u=decode(words*step,tree()).reshape(*w.shape[:2],n)
    x=buildX(u,w);h=cpu(p.H)
    o0=solve(x,h,p.g0,-1.43*w.sum(1).ravel(),maxiter=65)
    o0=select(x,h,p.g0,w,o0,3.914932).reshape(w.shape[0],w.shape[2])
    _,Q=np.linalg.eigh(h-unpack(o0.ravel()@x))
    table=np.vstack([signed(Q.T,bits),words])
    base=dbl(table*step);wt=dbl(w);off=dbl(o0)
    record=dict(source=name,bits=bits,logs=[])
    best=np.inf;wout=oout=wordsout=None
    def consider(stage,ang,W,O):
        nonlocal best,wout,oout,wordsout
        with T.no_grad():
            m=p.eval(ang,W,O,step)
            value=float(loss(m))
            row=dict(stage=stage,loss=value,metrics=cpu(m).tolist())
            record['logs'].append(row)
            if value<best:
                best=value;wout=W.detach().clone();oout=O.detach().clone()
                wordsout=T.round(ang.detach()/step).long()%(1<<bits)
        print(name,stage,row,flush=True)
    consider('initial',base,wt,off)
    v=decode_gpu(base[:n])
    for reg in (.003,.1):
        W,O=reweight(p,dbl(u),wt,off,v,reg)
        consider('QP'+str(reg),base,W,O)
    for ste in (True,False):
        theta=wordsout.double()*step
        w0=wout;o0=oout
        params=[T.zeros_like(w0,requires_grad=True),T.zeros_like(o0,requires_grad=True)]
        if ste:params.append(T.zeros_like(theta,requires_grad=True))
        def unpack_params():
            ang=theta+(step*.1*params[2] if ste else 0.)
            return ang,w0+.005*params[0],o0+.025*params[1]
        optim=T.optim.LBFGS(params,lr=.65,max_iter=steps,history_size=10,tolerance_grad=1.e-12,tolerance_change=1.e-15,line_search_fn='strong_wolfe')
        def closure():
            optim.zero_grad(set_to_none=True)
            m=p.eval(*unpack_params(),step)
            L=loss(m)*1000.
            L.backward()
            return L
        optim.step(closure)
        consider('joint_STE' if ste else 'joint_fixed',*unpack_params())
    out=name+'_joint'
    W=cpu(wout);O=cpu(oout);table=cpu(wordsout)
    U=decode(table[n:]*step,tree()).reshape(*W.shape[:2],n)
    data=dict(ref.load_fixed_shifts());data.update(U=U,W=W,tree_edges=tree(),angle_words=table,H2_I=O+W.sum(1))
    np.savez(out+'.npz',**data)
    record['bound']=p.fixed_bound(U)
    record['best_loss']=best
    record['peak_gpu_allocated']=T.cuda.max_memory_allocated()
    write(out+'.json',record)
    print(out,record['bound'],flush=True)
if __name__=='__main__':
    print(T.__version__,T.cuda.get_device_name(),flush=True)
    p=Physics()
    names=['r10b94c38','r15b63c26','r12b79c32','r30b31c13','r16b59c24']
    tasks=[(a+'_d'+str(b),b) for b in (7,8,6) for a in names]
    if len(sys.argv)>1:tasks=[(a.split(':')[0],int(a.split(':')[1])) for a in sys.argv[1:]]
    for name,b in tasks:
        if not Path(name+'_joint.json').exists() and Path(name+'.npz').exists():train_case(p,name,b,steps=28 if b==7 else 17)


