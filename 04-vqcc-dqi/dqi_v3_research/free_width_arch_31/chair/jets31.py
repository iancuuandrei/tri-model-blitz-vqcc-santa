# SPDX-License-Identifier: Apache-2.0
"""A homogeneous lift of three consecutive Hasse coordinates at a quadratic
place. The carry representation is tested without any intermediate division.
Only the fixed public DQI circuit benchmark. No circuit serialization.
"""
import json,sys,hashlib,importlib.util
from pathlib import Path
from functools import cache
from collections import Counter
import numpy as np
HOME=Path(__file__).resolve().parents[1]
LAB=HOME.parent
def old(i):return LAB/('free_width_arch_%02d'%i)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def lib(name,p,pin):
    assert digest(p)==pin
    sp=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
F=lib('f31',old(29)/'max_frontier/check.py','b74db623ede1fbb38922a9f3fea2d64379abed95c41cca13ed83a308403e414b')
S=lib('s31',old(29)/'max_sparse/check.py','7fd1c1579e2f2de2dc0459e83d5be37a74f9981b228f8e0f7d09ca2d0d5d9715')
Z=F.Z
times,sq,inv,mul,eq,zeros=F.times,F.square,F.recip,F.mul,F.equal,F.zero
def canon(a):return np.ascontiguousarray(a,dtype='<u2').tobytes()
def sha(a):return hashlib.sha256(canon(a)).hexdigest()
def save(tag,ver,proj=None):
    if '--fast' in sys.argv:return
    q=HOME/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=ver,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,**(proj or {})))
    b=json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)
    if '--replay' in sys.argv:assert read(q)==json.loads(b)
    else:q.write_text(b+'\n',encoding='utf8')
    print('VERIFIED',tag,digest(q),flush=True)

def root(z):
    # sqrt(theta) = theta+sqrt(2048).
    a,b=F.ROOT[z[0]],F.ROOT[z[1]]
    return np.stack((a^mul(2464,b),b))
def one(n):
    w=zeros(2,n);w[0]=1;return w
def power3(x):return times(sq(x),x)
def public(a):return np.array([[a],[1]],Z)
def constant(x):return np.array([[x],[0]],Z)
def point(d,s):
    # d0+d1*(theta+s), or the inverse coefficient conversion.
    return np.stack((d[0]^mul(s,d[1]),d[1]))
def delta(s):return int(2048^s^int(F.SQ[s]))
S3=(3092,4045,4033,3890,2089,3639,3133,2502)
@cache
def shifts():
    blocked={v for rr in S.family() for v in rr}|set(S3)
    return tuple(s for s in range(0,4096,2) if delta(s) not in blocked)[:12]
# Each value below is repeated by its multiplicity. There is no exceptional
# point at 0 or infinity. All coefficients are independent of the input.
def geometry():
    return tuple(zip(shifts(),[3]*11+[2],strict=True))
def conv(a,b):
    # public 3-term series over F
    c=np.zeros(3,Z)
    for i in range(3):c[i:]^=mul(a[i],b[:3-i])
    return c
def recip3(a):
    assert a[0]
    h=np.zeros(3,Z);h[0]=F.INV[a[0]]
    for i in (1,2):h[i]=mul(h[0],np.bitwise_xor.reduce(mul(a[1:i+1],h[i-1::-1])))
    eq(conv(a,h),np.array([1,0,0],Z));return h
def scale(h,z):
    # Series in E multiplied by a public series in F.
    b=np.zeros_like(z)
    for i in range(len(b)):b[i:]^=mul(h[i],z[:len(b)-i])
    return b
def muljet(a,b):
    y=np.zeros_like(a)
    for i in range(len(a)):y[i:]^=times(a[i],b[:len(a)-i])
    return y
def inverse3(a):
    y=np.zeros_like(a);y[0]=inv(a[0])
    assert y[0].any(0).all()
    for i in range(1,len(a)):
        y[i]=times(y[0],np.bitwise_xor.reduce(times(a[1:i+1],y[i-1::-1]),axis=0))
    return y
def qjet(t,s):return np.array([delta(t)^delta(s),1,1],Z)
def pjet(p,s):
    z=zeros(3,2,p.shape[-1]);z[0]=point(p,s);z[1,0]=p[1]
    return z

@cache
def data_basis():
    M=np.array([1],Z)
    for s,k in geometry():
        for _ in range(k):
            M=np.pad(M,(2,0))^np.pad(M,(1,1))^np.pad(mul(delta(s),M),(0,2))
    assert M.shape==(71,) and M[-1]==1
    H=zeros(70,70)
    for i in range(70):H[i,:70-i]=M[i+1:]
    blocks=[]
    for s,k in geometry():
        y=zeros(3,2,70)
        for a in H[::-1]:
            z=times(y,public(s));z[1:]^=y[:2];z[0,0]^=a;y=z
        blocks.extend(y[:k])
    L=np.stack(blocks).reshape(70,70)
    return M,H,L,F.invmat(L)

def start(Y):
    u,r,h=Y
    # S=U/V. Z=V^3*[t^2]S and W=U^3*[t^2](1/S).
    return (u,one(u.shape[-1]),h,sq(r)^times(u,h))
def translate(state,c,drop=0):
    # s -> s+c. No division at an intermediate zero or pole.
    u,v,z,w=state
    a,b,h=c
    k=times(h,sq(v))
    zp=z if drop==1 else z^times(k,v)
    wp=w^times(a,zp)
    if drop!=2:wp^=times(k,u)
    if drop!=3:wp^=times(sq(b),power3(v))
    return (u^times(a,v),v,zp,wp)
def swap(state):
    u,v,z,w=state
    return v,u,w,z
def next4(state,c,back=False):
    return swap(translate(state,c)) if back else translate(swap(state),c)
def unpack(state):
    # True local denominator may vanish. Select the nonzero chart.
    u,v,z,w=state
    nz=u.any(0);assert (nz|v.any(0)).all()
    den=np.where(nz,u,v)
    r=inv(den)
    E=root(times(u,z)^times(v,w))
    return nz,np.stack([times(np.where(nz,v,u),r),times(E,sq(r)),times(np.where(nz,w,z),power3(r))])
def direct_jet(n,d):
    nz=n[0].any(0)
    return nz,muljet(np.where(nz,d,n),inverse3(np.where(nz,n,d)))
def restore_word(pair):
    # Only the two output polynomials enter here. Public factors are
    # disjoint from both the padding family and the split locator.
    ans=[]
    for s,k in geometry():
        y=[]
        for poly in (pair[:36],pair[36:]):
            a=zeros(3,2,pair.shape[-1])
            for t in poly[::-1]:
                b=times(a,public(s));b[1:]^=a[:2];b[0,0]^=t;a=b
            y.append(a)
        D,A=y
        assert D[0].any(0).all()
        ans.extend(muljet(A,inverse3(D))[:k])
    return F.lin(data_basis()[3],np.stack(ans).reshape(70,-1))[::-1].T.copy()
