# SPDX-License-Identifier: Apache-2.0
"""Preserve H exactly while changing the gap through the rank-one offset direction."""
from metrics import *
from solve_sos import solve,select,signed
def compensate(w,o,h,g0,u,bits,name):
    x=buildX(u,w);hp=h-unpack(o.ravel()@x)
    d,Q=np.linalg.eigh(hp)
    words=signed(Q.T,bits)
    base=g0+np.sum(abs(d)-d);pre=base+.5*np.sum(o*o);target=3.914940
    if base>=target:raise ValueError(base)
    scale=np.sqrt((pre-base)/(target-base))
    p=o/np.linalg.norm(o,axis=1,keepdims=True)
    nw=w+(scale-1.)*(w@p[...,None])@p[:,None,:];no=o/scale
    assert np.max(abs(w@o[...,None]-nw@no[...,None]))<1e-11
    print(name,'original gap',pre,'rank-one scale',scale,flush=True)
    return nw,no,words
def fromref(name,bits,init='r3b316c139_s3_direct12',force=False):
    f=np.load('reference.npz');h=f['a'];g0=float(f['g0'])
    z=np.load(name+'.npz');w=z['w'].astype(float);u=z['u'].astype(float)
    q=z['words'].reshape(-1,75) if 'words' in z else signed(u,bits).reshape(-1,75)
    q=q.astype(np.int64)%(1<<bits)
    U=decode(q*(np.pi/2**(bits-1)),tree()).reshape(*w.shape[:2],n)
    X=buildX(U,w);start=np.load(init+'.npz');o=start['H2_I']-start['W'].sum(1)
    if o.shape!=(w.shape[0],w.shape[2]):o=-1.43*w.sum(1);force=True
    if force:o=solve(X,h,g0,o.ravel(),maxiter=85).reshape(o.shape)
    w,o,v=compensate(w,o,h,g0,U,bits,name)
    dest=name+'_b'+str(bits)+'_scaled'
    report=save_table(dest+'.npz',np.vstack([v,q]),tree(),w,o,bits)
    return dest,report
if __name__=='__main__':
    for a in sys.argv[1:]:
        path,bro=a.split(':')
        fromref(path,int(bro))

