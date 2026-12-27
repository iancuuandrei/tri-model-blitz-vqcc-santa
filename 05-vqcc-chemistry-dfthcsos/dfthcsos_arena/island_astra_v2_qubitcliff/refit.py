# SPDX-License-Identifier: Apache-2.0
"""Exact cyclic block minimization under independent copy rank caps."""
from pathlib import Path
import numpy as np
from bounds import CACHE,D
from compact import unit,proj,blocks,err
from time import monotonic
import json
PRIOR=Path('../island_astra_real_femoco_freeangle')
def invroot(m):
    s,v=np.linalg.eigh(m)
    assert np.min(s)>1.e-10
    return (v/np.sqrt(s[:,None,:]))@v.transpose(0,2,1)
def align(w,w0,o0):
    idx=np.argsort(-(np.linalg.norm(w0,axis=1)+.15*abs(o0+w0.sum(axis=1))),axis=1)[:,:w.shape[-1]]
    keep=np.take_along_axis(w0,idx[:,None],axis=2)
    a,_,b=np.linalg.svd(w.transpose(0,2,1)@keep,full_matrices=False)
    return w@(a@b)
def initial(u,w,h):
    r,b,n=u.shape
    p=proj(unit(u))
    whitening=invroot(p@p.transpose(0,2,1))
    v=whitening@p
    # Kernels between two groups' orthogonalized projector frames.
    a=(u.reshape(-1,n)@u.reshape(-1,n).T)**2
    g=a.reshape(r,b,r,b).transpose(0,2,1,3)
    g=np.ascontiguousarray((whitening[:,None]@g)@whitening[None])
    y=(v.reshape(-1,D)@h).reshape(v.shape)@v.transpose(0,2,1)
    z=np.linalg.solve(whitening,w)
    return whitening,g,y,z
def minimize_blocks(u,w0,o0,h,c,sweeps=15,tag='trial'):
    start=monotonic()
    r,b,n=u.shape
    L,g,y,z=initial(u,w0,h)
    q,d,_=np.linalg.svd(z,full_matrices=False)
    z=q[:,:,:c]*d[:,None,:c]
    m=z@z.transpose(0,2,1)
    # e[i] is the current residual projected onto the whitened group i.
    e=y.copy()
    for i in range(r):
        gi=g[:,i]
        e-=(gi@m[i])@gi.transpose(0,2,1)
    rs=float(np.sum(h*h)-np.sum(m*(y+e)))
    out=[]
    print('start',tag,np.sqrt(rs),monotonic()-start,flush=True)
    for it in range(sweeps):
        order=range(r) if it%2==0 else range(r-1,-1,-1)
        for i in order:
            loc=m[i]+e[i]
            lam,v=np.linalg.eigh((loc+loc.T)/2)
            z[i]=v[:,-c:]*np.sqrt(np.maximum(lam[-c:],0.))
            new=z[i]@z[i].T
            dm=new-m[i]
            rs+=float(np.sum(dm*(dm-2*e[i])))
            m[i]=new
            gi=g[:,i]
            e-=(gi@dm)@gi.transpose(0,2,1)
        cur={'sweep':it+1,'error_2':float(np.sqrt(rs))}
        out.append(cur)
        print(tag,cur,monotonic()-start,flush=True)
        if it in (0,3,7,sweeps-1) or (it+1)%10==0:
            w=align(L@z,w0,o0)
            np.savez('fits/'+tag+'.npz',W=w)
            Path('fits/'+tag+'.json').write_text(json.dumps(out,indent=2))
    chk=err(u,w,h)
    print(tag,'checked',chk,flush=True)
    assert abs(chk-cur['error_2'])<1.e-7
    return w
def main():
    import sys
    Path('fits').mkdir(exist_ok=True)
    with np.load(CACHE/'femoco_ref_cache.npz') as data:
        h=data['H2_mat']
    with np.load(PRIOR/'quartet_compact.npz') as d:
        u=unit(d['U'])
        w=d['W']
        o=d['H2_I']-w.sum(1)
    for arg in sys.argv[1:]:
        c,n=map(int,arg.split('x'))
        new=minimize_blocks(u,w,o,h,c,n,f'fixed{c}')
if __name__=='__main__':main()
