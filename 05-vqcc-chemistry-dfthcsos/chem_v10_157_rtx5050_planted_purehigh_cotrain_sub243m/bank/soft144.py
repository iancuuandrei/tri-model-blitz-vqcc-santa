# SPDX-License-Identifier: Apache-2.0
"""Single-thread CPU fallback for the five-word templates."""
import ctypes as ct,numpy as np,sys
import project96 as p,ten96,bank_solver82 as bank
from codes import lookup,parity
lib=ct.CDLL(str(p.HERE/'soft144.dll'))
lib.five.argtypes=[ct.c_int]*2+[ct.c_void_p]*4
lib.five.restype=None
orig=ten96.solve;reg=p.project_regular;prices=bank.prices
def five(cost,lut,k,words):
 n=len(cost);C=np.ascontiguousarray(cost,'f8');L=np.ascontiguousarray(lut,'u2')
 assert C.shape==(n,5,64) and L.shape==(5,64) and 1<=k<=14 and L.max()<1<<k
 a=np.empty((n,1<<k));b=np.empty(a.shape,'u4') if words else None
 lib.five(n,k,L.ctypes.data,C.ctypes.data,a.ctypes.data,b.ctypes.data if words else None)
 return a,b
def cost(q,g,h,floor):
 d=bank.signed(np.arange(64))-bank.signed(q)[...,None]
 b=h[...,None]*d*d
 v=b+g[...,None]*d
 return v if floor<0 else np.maximum(v,b*floor)
def solve(q,g,h,P,k,goals=None,radius=6,floor=.03):
 if q.shape[1]!=5 or radius!=63:return orig(q,g,h,P,k,goals,radius,floor)
 y,z=five(cost(q,g,h,floor),lookup(P),k,goals is not None)
 if goals is None:return y
 rows=np.arange(len(q))
 out=bank.unpack5(z[rows,goals]);out|=(out&32)<<1
 assert np.array_equal(parity(out,P),goals)
 return out,y[rows,goals]
def fastprice(c,P,return_words=True):
 if return_words:return prices(c,P,True)
 return five(c,bank._lookup(P),30-len(P),False)
def regular(x,g,h,ch,T,floor=.02):
 if T.shape[1]==1:return reg(x,g,h,ch,T,floor)
 k=30-ch['mode'];P=np.array(ch['P'],'u2')
 if len(x)>256:return np.concatenate([regular(x[i:i+256],g[i:i+256],h[i:i+256],ch,T[i:i+256],floor) for i in range(0,len(x),256)])
 out=x.copy()
 a=np.arange(len(x));s=np.arange(1<<k)
 bills=np.zeros((len(a),len(s)));maps=[]
 for j in range(T.shape[1]):
    kj=ch.get('first_k',k) if j==0 else k
    mask=(1<<kj)-1
    sl=slice(5*j,5*j+5)
    y,z=five(cost(x[:,sl],g[:,sl],h[:,sl],floor),lookup(P&mask),kj,True)
    bills+=y[a[:,None],(T[:,j,None]^s)&mask];maps.append((mask,z,sl))
 anchor=bills.argmin(1)
 for j,(mask,z,sl) in enumerate(maps):
    out[:,sl]=bank.unpack5(z[a,(anchor^T[:,j])&mask])
 out|=(out&32)<<1
 return out
def install():
 import chain,one96
 rng=np.random.default_rng(42)
 for k in (8,10,12):
    P=chain.basis(11,k);q=(rng.integers(-32,32,(23,5))%128).astype('u1');g=rng.normal(size=q.shape);h=rng.random(q.shape)
    for goal in (None,rng.integers(1<<k,size=len(q),dtype='u2')):
        a=orig(q,g,h,P,k,goal,63,.02);b=solve(q,g,h,P,k,goal,63,.02)
        x,y=(a,b) if goal is None else (a[1],b[1])
        assert np.allclose(x,y,atol=2e-13,rtol=2e-14)
 c=rng.random((8,5,64),dtype='f4')
 assert np.allclose(fastprice(c,p.GP,False)[0],prices(c,p.GP,False)[0],atol=1.e-13,rtol=1.e-14)
 bank.prices=fastprice
 for m in list(sys.modules.values()):
    if getattr(m,'__dict__',{}).get('solve') is orig:m.solve=solve
    if getattr(m,'__dict__',{}).get('project_regular') is reg:m.project_regular=regular
 print('CPU trellis matched #98',flush=True)
