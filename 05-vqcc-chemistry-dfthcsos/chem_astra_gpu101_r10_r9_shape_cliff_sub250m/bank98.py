# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
"""Reopen four-row L12 parity checks, screen jointly and check the full nonlinear objective."""
from joint96 import *
from functools import lru_cache
@lru_cache(None)
def tables():
    cond=ct.CDLL(str(HERE/'bank98.dll')).conditional98
    cond.restype=None;cond.argtypes=[ct.c_int]+[ct.c_void_p]*5
    solver=ct.CDLL(str(HERE/'coset93.dll')).coset93;solver.restype=ct.c_double
    codes=combos(GP.astype('u4')@(np.uint32(1)<<np.arange(30,dtype='u4')))
    return cond,solver,codes
def price(q,g,h):
    cond,solver,codes=tables()
    n=len(q)
    assert q.shape==g.shape==h.shape==(n,10) and n%16==0
    q=np.ascontiguousarray(q,'u1');g=np.ascontiguousarray(g,'f8');h=np.ascontiguousarray(h,'f8')
    f=np.empty((n,5,64),'f4');root=np.empty(f.shape,'u1')
    cond(n,ptr(q),ptr(g),ptr(h),ptr(f),ptr(root))
    old=bank.pack5(q[:,:5]^q[:,5:])
    out=old.copy()
    for i in range(0,n,16):
        z=solver(1,28,ptr(f[i:]),ptr(codes),ptr(old[i:]),ptr(out[i:]))
        assert np.isfinite(z)
    d=bank.unpack5(out);r=root[np.arange(n)[:,None],np.arange(5),d]
    y=bank.physical(np.column_stack((r,r^d)),q)
    assert np.array_equal(bank.pack5(y[:,:5]^y[:,5:]),out)
    return y
def joint_blocks(q,alt,w,tree,loc,block,u,y,res,grad_one=None):
    """For each group t, Delta_t = B_t^T D_t + D_t^T B_t with B_t=A_t+K_tt D_t/2."""
    if not len(loc):return q.copy(),0,0.
    block,perm=np.unique(block,return_inverse=True)
    order=np.argsort(perm);loc=loc[order];perm=perm[order]
    start=np.r_[0,np.flatnonzero(np.diff(perm))+1]
    d=proj(decode(alt[loc],tree))-proj(u[loc])
    c=np.zeros((len(loc),len(w),w.shape[2]))
    c[np.arange(len(loc)),loc//127]=w.reshape(-1,w.shape[2])[loc]
    c=c.reshape(len(loc),-1)
    b=c@y
    for i,j in zip(start,np.r_[start[1:],len(loc)]):
        b[i:j]+=.5*(c[i:j]@c[i:j].T)@d[i:j]
    lin=4*np.einsum('ij,ij->i',b,d@res)
    bd=b@d.T
    gram=2*((b@b.T)*(d@d.T)+bd*bd.T)
    if grad_one is not None:
        z,rows,e,U,match,alpha=grad_one
        delta=z[loc,None]*(d-(d@proj(U.T[match]).T)@proj(rows))
        lin+=2*alpha*(delta@pack(e))
        gram+=alpha*(delta@delta.T)
    linear=np.add.reduceat(lin,start)
    G=np.add.reduceat(np.add.reduceat(gram,start,axis=0),start,axis=1)
    gain=linear+G.diagonal()
    active=np.ones(len(start),bool)
    total=0.
    while active.any():
        j=np.where(active,gain,np.inf).argmin()
        if gain[j]>=-1.e-16:break
        total+=gain[j]
        gain+=2*G[j]
        active[j]=False
    after=q.copy();change=loc[~active[perm]];after[change]=alt[change]
    # Two distinct row sets can affect the same W block. Their additional
    # D_i^T C_i C_j^T D_j term is small, but the complete proposal is always
    # re-evaluated in refresh before acceptance. Independently audit this term.
    if __name__=="__main__" and grad_one is None:
        take=~active[perm]
        group=perm[take]
        t=c[take];d0=d[take]
        cross=d0.T@((t@t.T)*(group[:,None]!=group[None,:]))@d0
        y1=y+t.T@d0
        r1=res+(y1.T@y1-y.T@y)
        total+=2*np.vdot(r1,cross)-np.vdot(cross,cross)
    return after,len(change),total
def refresh(raw,q,w,o,spec,alpha=0.,margin=1.006):
    u,y,res,g,h=derivatives(raw,q[76:],w,raw.e)
    rows=decode(q[:76],raw.e);H=raw.base-unpack(o.ravel()@y)
    e,ev,U,vals,perm=matched(H,rows)
    adj=np.empty_like(ev);adj[perm]=proj(rows)@pack(e)
    z=(w@o[:,:,None]).reshape(-1)
    if alpha:
        extra=alpha*z[:,None]*(u@(e-(U*adj)@U.T))
        add,amp=chart_gradient(q[76:],raw.e,extra)
        g+=add/STEP;h+=.5*alpha*(amp*z[:,None])**2
    data=(z,rows,e,U,perm,alpha) if alpha else None
    opts=q[76:].copy()
    # Full two-body banks only. The initial mixed bank and partial final bank stay unchanged.
    sl=slice(4,len(u)-(len(u)+76)%16)
    for ch in spec:
        if ch['mode']!='omega':continue
        s=slice(5*ch['start'],5*ch['stop'])
        opts[sl,s]=price(q[76:][sl,s],g[sl,s],h[sl,s]*margin)
    loc=np.flatnonzero(np.any(opts!=q[76:],axis=1))
    # Rows 6, 7, 14 and 15 are independent. The four members of each other check stay together.
    grp=np.array([0,0,1,1,2,2,3,4,0,0,1,1,2,2,5,6])
    block=(loc+76)//16*7+grp[(loc+76)%16]
    old=1000*np.linalg.norm(res)
    alt,n,change=joint_blocks(q[76:],opts,w,raw.e,loc,block,u,y,res,data)
    qc=q.copy();qc[76:]=alt;verify_partition(qc,spec)
    y2=y_of(decode(alt,raw.e),w)
    new=1000*np.linalg.norm(y2.T@y2-raw.target)
    if __name__=='__main__' and not alpha:assert abs(new**2-old**2-change*1.e6)<1.e-6, (new,old,change*1.e6,new**2-old**2, len(loc),n)
    newe=1000*np.linalg.norm(matched(raw.base-unpack(o.ravel()@y2),rows)[0])
    olde=1000*np.linalg.norm(e)
    info('bank',alpha,len(loc),n,change*1.e6,old,new,olde,newe)
    if new*new+alpha*newe**2<=old*old+alpha*olde**2:q[:]=qc
    return n
if __name__=='__main__':
    checkenv()
    p=HERE/'arms'/sys.argv[1]/'coupled0.npz'
    q,w,o=loadq(p);raw=Raw();raw.dual();raw.e=np.load(p)['tree_edges']
    spec=json.loads((p.parent/'config.json').read_text())['chains'];derive(q,spec)
    for alpha in (0.,.04):refresh(raw,q,w,o,spec,alpha)
    print('passed',cpu_info())


