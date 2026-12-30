# SPDX-License-Identifier: Apache-2.0
"""A 107-dimensional cover leaves one single. Fuse singles from two charts for one CCX."""
from banks84 import *
def odd(X,seed):
    H,L,m=X.shape;assert (H,L,m)==(92,5,24)
    M=X[1:].reshape(H-1,L*m)
    phi=lead._gf2_nullspace(M);d=len(phi);log=np.zeros(64,'i4')
    assert d==29
    p=np.ascontiguousarray(phi.reshape(-1,L,m).astype('u4')@(np.uint32(1)<<np.arange(m,dtype='u4')),dtype='u4')
    buf=np.zeros((256,3),'u4')
    n=ranklib.plane84(m,L,d,13,16,seed,8,p.ctypes.data,buf.ctypes.data,log.ctypes.data)
    if n==0:raise ValueError(('pool',seed))
    assert n==53
    ps=buf[:n].astype(int).tolist()
    B=np.array([np.outer(unpack(z,L),unpack(s,m)).ravel() for s,a,b in ps for z in [a,b]],'u1').T
    # Compute the selected normals, including the missing one-dimensional pivot.
    R=lead._gf2_nullspace(np.vstack([B.T,M]));assert len(R)==13
    allq=lead._gf2_nullspace(B.T);assert len(allq)==14
    extra=next(c for c in allq if np.any((M@c)&1))
    yy=np.vstack([R,extra]).reshape(14,L,m).astype('u4')@(np.uint32(1)<<np.arange(m,dtype='u4'))
    return ps,B,M,yy,log[:14].tolist()
def lincond(Y,L):
    z=np.bitwise_xor.reduce(Y[:,list(bits(L))],axis=1).tolist()
    z[-1]|=1<<24
    return z
def compatible(a,b):
    # At second stage, singleton support is confined to the two public address wires.
    for y in range(1,32):
        for z in range(1,4):
            mat={}
            for t in lincond(a,y)+lincond(b,z):
                lead._add(mat,t&0xffffff,t>>24)
            # Solve augmented equations in increasing pivot order.
            s=0
            for j in sorted(mat):
                row,rhs=mat[j]
                if (row&s).bit_count()%2!=rhs:s|=1<<j
            if all((t&s).bit_count()%2==(t>>24) for t in lincond(a,y)+lincond(b,z)):
                return y,z,s
    raise ValueError('no matching singleton')
def finish(X,res,s,y,fan,cols):
    ps,B,M,yy,log=res
    B=np.column_stack([B,np.outer(unpack(y,5),unpack(s,24)).ravel()])
    H=lead._gf2_solve_mat(B,M.T)
    assert np.array_equal(B@H&1,M.T)
    z=[(v,a,b,pack(H[2*i])<<1,pack(H[2*i+1])<<1) for i,(v,a,b) in enumerate(ps)]
    tail=pack(H[-1])<<1
    matcheck(X,z+[(s,y,0,tail,0)])
    return dict(cols=cols,pairs=[(xor(fan,v),a,b,f,g) for v,a,b,f,g in z],codim=13,pool=log,rank=91,basis_weights=[v.bit_count() for v,_,_,_,_ in z]),tail
def joint(x,y,seed=84):
    A,idx,fan=coeffs(x,y);assert len(idx)==24
    P,Q,R=G555
    a,b,c=A[:,P],A[:,Q],A[:,R]
    for j in range(20):
        try:
            u=odd(a,seed+20*j);v=odd(b,seed+20*j+1)
            y1,y2,s=compatible(u[3],v[3])
            break
        except ValueError:pass
    else:raise ValueError('join failed')
    left,f=finish(a,u,s,y1,fan,P+Q[:2]);right,g=finish(b,v,s,y2,fan,Q)
    left['pairs'].append((xor(fan,s),y1,y2<<5,f,g))
    left.update(joined_mask=s,joined_y=y1,joined_z=y2,search_seed=seed+20*j)
    left['basis_weights'].append(s.bit_count())
    ps,info=solve84(c,[12,10],seed+3,16,4)
    third=dict(info,cols=R,pairs=[(xor(fan,v),a,b,f,g) for v,a,b,f,g in ps],basis_weights=[v.bit_count() for v,_,_,_,_ in ps])
    return [left,right,third]
def besttoggle(x,y,k,gs):
    for seed in range(84,101):
        raw,st=assemble(x,y,gs,k,seed,'toggle',label='M16_joined_fives')
        if st['hi']==91:break
    assert st['hi']==91
    return raw,st
def run():
    y,r=table('f10')
    for k in [14]+r['followers'][:-1]:
        tag=f'join_f10_{k}'
        if Path('runs/'+tag+'.json').exists():continue
        x,z=ends(y,k);gs=joint(x,z)
        save('runs/'+tag+'_planes.json',gs)
        raw,st=besttoggle(x,z,k,gs)
        record(tag,raw,st,x,z,dict(m=24,joint_subset=gs[0]['joined_mask'],mixed_converted=5))
    print(rss())
if __name__=='__main__':run()
