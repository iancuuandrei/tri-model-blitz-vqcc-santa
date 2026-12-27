# SPDX-License-Identifier: Apache-2.0
"""Real FeMoCo factor and angle operations, using a packed symmetric basis."""
import numpy as np
from reference_data import D,N,pack,unpack,unit,P,Q,SCALE
from pathlib import Path
from scipy.optimize import minimize
from scipy.linalg.blas import dsyrk
from scipy.optimize import linear_sum_assignment
import json

def get_data():
    if not Path('problem.npz').exists():
        from reference_data import setup
        setup()
    with np.load('problem.npz') as data:
        return dict(data)

def fproj(u):
    v=u.reshape(-1,N)
    return ((v.T[P]*v.T[Q]).T*SCALE).reshape(*u.shape[:2],D)

def factors(u,w):
    return (w.transpose(0,2,1)@fproj(unit(u))).reshape(-1,D)

def gram(x):
    a=dsyrk(1.,x.T,lower=1)
    return a+np.tril(a,-1).T

def residual(data,x):
    return gram(x)-data['v']

def one(data,x,o):
    h=data['h1']-unpack(o.ravel()@x)
    ev,vec=np.linalg.eigh(h)
    return h,ev,vec.T

def summary(data,x,w,o):
    h,ev,basis=one(data,x,o)
    g=float(data['gap0']+np.abs(ev).sum()-ev.sum()+.5*np.sum(o**2))
    lamb=float(np.abs(ev).sum()+.25*np.sum((abs(w).sum(1)+abs(w.sum(1)+o))**2))
    return dict(E_gap=g,Lambda=lamb,lambda_eff=float(np.sqrt(g*(2*lamb-g))))

def encode(u,edges,bits):
    v=u.copy().reshape(-1,N)
    t=np.zeros((len(v),N-1))
    for k in range(N-2,-1,-1):
        a,b=edges[k]
        t[:,k]=np.arctan2(v[:,b],v[:,a])
        v[:,a]=np.hypot(v[:,a],v[:,b])
    return np.rint(t*((1<<bits)/(2*np.pi))).astype(np.int32)%(1<<bits)

def decode(z,edges,bits,live=False):
    a=np.zeros((len(z),N))
    a[:,0]=1.
    care=np.zeros_like(z,dtype=bool)
    t=z*(2*np.pi/(1<<bits))
    s,c=np.sin(t),np.cos(t)
    if live:
        s[z%(1<<(bits-1))==0]=0
        c[z%(1<<(bits-1))==1<<(bits-2)]=0
    for k,(i,j) in enumerate(edges):
        care[:,k]=a[:,i]!=0.
        a[:,j]=a[:,i]*s[:,k]
        a[:,i]*=c[:,k]
    return (a,care) if live else a

def error1(z,edges,bits,h,ev,basis):
    q=unit(decode(z,edges,bits))
    a,b=linear_sum_assignment(-abs(q@basis.T))
    return np.linalg.norm((q[a].T*ev[b])@q[a]-h)

def projected(u,w,o):
    scores=w.transpose(0,2,1)@(u@u.transpose(0,2,1))**2@w
    vals,basis=np.linalg.eigh(scores)
    rot=basis[:,:,::-1]
    return vals[:,::-1],w@rot,(o[:,None]@rot)[:,0],rot

def leverages(u,w):
    # Removing a leaf changes the pair-space matrix by p y^T + y p^T
    # where p=u_i u_i^T and y=sum_j <w_i,w_j>p_j - 0.5 |w_i|^2 p.
    g=(u@u.transpose(0,2,1))**2
    m=w@w.transpose(0,2,1)
    n=np.arange(m.shape[1])
    cross=np.sum((m@g)*m,axis=2)
    m[:,n,n]*=.5
    importance=2*np.sum((m@g)*m,axis=2)+2*(m*g).sum(2)**2
    return np.sqrt(np.maximum(importance,0)),np.sqrt(np.maximum(cross,0))

def diagnose(data):
    u,w,o,e=(data[i] for i in ('u','w','o','edges'))
    sig,w1,o1,rot=projected(u,w,o)
    np.set_printoptions(precision=7,suppress=True,linewidth=150)
    print("singular tail est",np.sqrt(np.cumsum((sig[:,::-1]**2).sum(0)))[::-1])
    dev,lev=leverages(u,w)
    print("per leaf penalty",np.percentile(dev,[0,1,5,10,20,50,90,98,100]))
    print("prune est",np.sqrt(np.cumsum(np.sort(dev.ravel())**2))[[1,10,50,100,200,300,500,700,1000,1500,2000,2500,3000]])
    print("ranks",np.sum(sig>2.e-4,axis=1))
    print("global C needed",np.searchsorted(np.cumsum(np.sort(sig.ravel())**2),np.array([.002,.004,.006,.008,.01,.015])**2))
    for k in [60,36,32,28,24,21]:
        x=factors(u,w1[:,:,:k])
        print("components",k,"residual",np.linalg.norm(residual(data,x)),summary(data,x,w1[:,:,:k],o1[:,:k]))
    for b in [12,11,10]:
        z=encode(u,e,b)
        v,care=decode(z,e,b,True)
        x=factors(v.reshape(u.shape),w)
        h,d,q=one(data,x,o)
        print("bits",b,"free",np.count_nonzero(~care),"residual",np.linalg.norm(residual(data,x)),error1(encode(q,e,b),e,b,h,d,q),summary(data,x,w,o))
        if b==12:
            print("sample error1",error1(data["words"][:76],e,b,h,d,q),"mismatch",np.sum(z!=data["words"][76:]))

if __name__=="__main__":
    diagnose(get_data())
