# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# Modified #93 for symbolic operation lists only.
# SPDX-License-Identifier: Apache-2.0
"""Astra 89. Extends Astra 86 to m=20 and m=22 with an unjoined fallback. Table-derived version of Astra 84's 5+5+5 follower.
Regenerate the two joined writes and the delayed last group from the mixed tensor.
"""
import ctypes as ct
import itertools, os, time
from pathlib import Path
import numpy as np
import gates77 as km
import leader as lead
from columns93 import pack, unpack, bits, xor, dbits, mixes, colbasis, gd
ranklib=ct.CDLL(str(Path(__file__).parent/'planes89.dll'))
ranklib.plane84.argtypes=[ct.c_int]*7+[ct.c_void_p]*3
ranklib.plane84.restype=ct.c_int
# Spanning flags. Each scratch product is formed once from its own flag and address bits.
G555=[[1,2,3,7,11],[4,8,12,13,14],[5,6,9,10,15]]
def tt(k,M=16):return pack((np.arange(M)&k)==k)
def coeffs(x,y,M=16):
    t=mixes(dbits(x^y),M);idx,fan=colbasis(t)
    Z=np.zeros(((len(x)+M-1)//M,M,len(idx)),dtype='u1')
    Z.reshape(-1,len(idx))[:len(t)]=t[:,idx]
    A=Z.copy()
    for b in range(M.bit_length()-1):
        a=np.arange(M);q=a[(a>>b)&1==1];A[:,q]^=A[:,q^(1<<b)]
    return A,idx,fan
def matcheck(X,ps):
    H,L,m=X.shape;Z=np.zeros_like(X)
    for s,a,b,f,g in ps:
        assert 0<s<1<<m and 0<=f<1<<H and 0<=g<1<<H
        Z^=(unpack(f,H)[:,None,None]*unpack(a,L)[None,:,None]^unpack(g,H)[:,None,None]*unpack(b,L)[None,:,None])*unpack(s,m)[None,None,:]
    assert np.array_equal(Z,X)
def solve84(X,dts,seed,bw=16,tries=3):
    H,L,m=X.shape
    M=X[1:].reshape(H-1,L*m)
    phi=lead._gf2_nullspace(M)
    d=len(phi);log=np.zeros(64,'i4')
    if d>63:phi=phi[np.random.default_rng(seed).permutation(d)[:63]]
    p=np.ascontiguousarray(phi.reshape(-1,L,m).astype('u4')@(np.uint32(1)<<np.arange(m,dtype='u4')),dtype='u4')
    buf=np.zeros((256,3),'u4')
    for dt in dts:
        if dt>d or dt<1 or (m*L-dt)%2:continue
        n=ranklib.plane84(m,L,len(p),dt,bw,seed+100*dt,tries,p.ctypes.data,buf.ctypes.data,log.ctypes.data)
        assert n>=0,n
        if n:break
    else:raise ValueError((m,L,d,dts,log[:20]))
    p=buf[:n].astype(int).tolist()
    B=np.array([np.outer(unpack(z,L),unpack(s,m)).ravel() for s,a,b in p for z in [a,b]],'u1').T
    G=lead._gf2_solve_mat(B,M.T)
    assert np.array_equal(B@G&1,M.T)
    out=[(s,a,b,pack(G[2*i])<<1,pack(G[2*i+1])<<1) for i,(s,a,b) in enumerate(p)]
    matcheck(X,out)
    return out,dict(m=m,L=L,matrix_rank=m*L-d,codim=dt,beam=bw,seed=seed,pool=log[:dt+1].tolist())
def odd(X,seed,dt,bw,tries):
    H,L,m=X.shape
    M=X[1:].reshape(H-1,L*m)
    phi=lead._gf2_nullspace(M);d=len(phi);log=np.zeros(64,'i4')
    assert L==5 and d>=dt and (m*L-dt)%2==1
    p=np.ascontiguousarray(phi.reshape(-1,L,m).astype('u4')@(np.uint32(1)<<np.arange(m,dtype='u4')),dtype='u4')
    buf=np.zeros((256,3),'u4')
    n=ranklib.plane84(m,L,d,dt,bw,seed,tries,p.ctypes.data,buf.ctypes.data,log.ctypes.data)
    if n==0:raise ValueError(('pool',seed,log[dt]))
    assert 2*n+1==m*L-dt
    ps=buf[:n].astype(int).tolist()
    B=np.array([np.outer(unpack(z,L),unpack(s,m)).ravel() for s,a,b in ps for z in [a,b]],'u1').T
    R=lead._gf2_nullspace(np.vstack([B.T,M]));assert len(R)==dt
    allq=lead._gf2_nullspace(B.T);assert len(allq)==dt+1
    extra=next(c for c in allq if np.any((M@c)&1))
    yy=np.vstack([R,extra]).reshape(dt+1,L,m).astype('u4')@(np.uint32(1)<<np.arange(m,dtype='u4'))
    return ps,B,M,yy,log[:dt+1].tolist()
def lincond(Y,L,m):
    z=np.bitwise_xor.reduce(Y[:,list(bits(L))],axis=1).tolist()
    z[-1]|=1<<m
    return z
def compatible(a,b,m):
    mask=(1<<m)-1
    for y in range(1,32):
        for z in range(1,4):
            mat={}
            cond=lincond(a,y,m)+lincond(b,z,m)
            for t in cond:lead._add(mat,t&mask,t>>m)
            s=0
            for j in sorted(mat):
                row,rhs=mat[j]
                if (row&s).bit_count()%2!=rhs:s|=1<<j
            if all((t&s).bit_count()%2==(t>>m) for t in cond):return y,z,s
    raise ValueError('no matching singleton')
def finish(X,res,s,y,fan,cols):
    ps,B,M,yy,log=res
    B=np.column_stack([B,np.outer(unpack(y,5),unpack(s,len(fan))).ravel()])
    H=lead._gf2_solve_mat(B,M.T)
    assert np.array_equal(B@H&1,M.T)
    z=[(v,a,b,pack(H[2*i])<<1,pack(H[2*i+1])<<1) for i,(v,a,b) in enumerate(ps)]
    tail=pack(H[-1])<<1
    matcheck(X,z+[(s,y,0,tail,0)])
    return dict(cols=cols,pairs=[(xor(fan,v),a,b,f,g) for v,a,b,f,g in z],codim=len(yy)-1,pool=log,rank=len(X)-1),tail

def group(X,cols,fan,dt,seed):
    pairs,info=solve84(X[:,cols],[dt],seed,16,5)
    return dict(info,cols=cols,pairs=[(xor(fan,v),a,b,f,g) for v,a,b,f,g in pairs])
def front(X,fan,join,seed,groups=G555):
    m=len(fan)
    P,Q,R=groups
    if not join:
        dt={20:8,22:12}[m]
        return [group(X,C,fan,dt,seed+i) for i,C in enumerate([P,Q])]
    dt={20:9,22:13}[m]
    u=odd(X[:,P],seed,dt,32,8);v=odd(X[:,Q],seed+1,dt,32,8)
    y1,y2,s=compatible(u[3],v[3],m)
    left,f=finish(X[:,P],u,s,y1,fan,P+Q[:2]);right,g=finish(X[:,Q],v,s,y2,fan,Q)
    left['pairs'].append((xor(fan,s),y1,y2<<5,f,g))
    left.update(joined_mask=s,joined_y=y1,joined_z=y2,search_seed=seed)
    return [left,right]
def factors(m,live):
    for x in live:
        if x&m==x and x^m in live:return x,x^m
    raise ValueError((m,list(live)))
