# SPDX-License-Identifier: Apache-2.0
from core84 import *
ranklib=ct.CDLL(str(ROOT/'rank84.dll'))
ranklib.plane84.argtypes=[ct.c_int]*7+[ct.c_void_p]*3
ranklib.plane84.restype=ct.c_int
# Spanning flags. Each scratch product is formed once from its own flag and address bits.
G555=[[1,2,3,7,11],[4,8,12,13,14],[5,6,9,10,15]]
G87=[list(range(1,9)),list(range(9,16))]
G447=[[1,2,3,7],[4,8,12,13],[5,6,9,10,11,14,15]]
def tt(k,M=16):return pack((np.arange(M)&k)==k)
def coeffs(x,y,M=16):
    t=mixes(dbits(x^y),M);idx,fan=colbasis(t)
    Z=t[:1472,idx].reshape(1472//M,M,-1)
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
def simple(X):
    H,L,m=X.shape;out=[]
    for j in range(0,m-1,2):
        u,v=([pack(w) for w in X[:,:,b].T] for b in [j,j+1])
        if L%2:
            out.append((3<<j,1,2,u[0],v[1]));u[1]^=v[1];v[0]^=u[0]
            I=[[1]+list(range(2,L)),[0]+list(range(2,L))]
        else:I=[list(range(L))]*2
        for arr,ls,s in [(u,I[0],1<<j),(v,I[1],2<<j)]:
            for a,b in zip(ls[::2],ls[1::2]):out.append((s,1<<a,1<<b,arr[a],arr[b]))
    if m%2:
        for i in range(0,L,2):out.append((1<<(m-1),1<<i,(1<<(i+1)) if i+1<L else 0,pack(X[:,i,-1]),pack(X[:,i+1,-1]) if i+1<L else 0))
    matcheck(X,out)
    return out,dict(m=m,L=L,codim=m*L-2*len(out),matrix_rank=m*L-len(null(X[1:].reshape(H-1,-1))))
def search(x,y,groups,seed=84,bw=16,tries=2,simple_only=False):
    A,idx,fan=coeffs(x,y)
    result=[]
    for i,cols in enumerate(groups):
        X=A[:,cols,:];m=len(idx);L=len(cols)
        dt=m//2+L-3
        dt-=((dt-L*m)&1)
        if simple_only or L*m<=91:ps,info=simple(X)
        else:
            try:ps,info=solve84(X,list(range(dt,1,-2)),seed+i,bw,tries)
            except ValueError:ps,info=simple(X)
        result.append(dict(info,cols=cols,pairs=[(xor(fan,s),a,b,f,g) for s,a,b,f,g in ps],basis_weights=[s.bit_count() for s,a,b,f,g in ps]))
    return result
def find(case,k,groups=G555,seed=84,bw=16,tries=3):
    x,y=ends(table(case)[0],k)
    t=time.time();a=search(x,y,groups,seed,bw,tries)
    print(case,k,[(z['matrix_rank'],z['codim'],len(z['pairs'])) for z in a],round(time.time()-t,2),rss(),flush=True)
    save('runs/'+case+'_'+str(k)+'_'+''.join(str(len(v)) for v in groups)+'_planes.json',a)
if __name__=='__main__':
    for c,k in [('77',14),('77',12),('f10',14),('77',1)]:find(c,k)
    find('77',1,G447)
    find('f10',14,G87,84,8,1)
