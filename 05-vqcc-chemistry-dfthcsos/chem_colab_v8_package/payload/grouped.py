# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Paired transition relocking and exact projected Gram updates."""
# Adapted for variable R/B/C, legal 16-row tails and fresh local inputs.
from physics import (np,proj,unpack,matched,decode,chart_gradient,N,STEP,tensor)
from codes import solve,parity,targets,signed
def y_of(u,w):
    r,b,c=w.shape
    return (w.transpose(0,2,1)@proj(u).reshape(r,b,-1)).reshape(r*c,-1)

def target(p,start,n):
    if 'labels' in p:return np.asarray(p['labels'][start:start+n],'u2')
    return targets(np.arange(start,start+n),p['masks'])
def check(z,plans,start):
    assert np.all(z>>6==(z>>5)&1)
    for p in plans:assert np.array_equal(parity(z[:,p['idx']],np.asarray(p["P"])),target(p,start,len(z)))
def trial_groups(q,g,h,plans,safety=1.,start=76):
    # Candidate blocks are non-overlapping. Every proposal stays on its own code.
    x=signed(q);trial=q.copy()
    occupied=set();groups=[]
    for p in plans:
        a=p['idx'];occupied.update(a);groups.append(a)
        trial[:,a],_=solve(q[:,a],g[:,a],safety*h[:,a],np.asarray(p['P']),p['k'],target(p,start,len(q)),5,-1)
    a=np.array(sorted(set(range(q.shape[1]))-occupied),int)
    if len(a):
        d=np.rint(-g[:,a]/np.maximum(2*safety*h[:,a],1.e-23)).clip(-2,2).astype(int)
        trial[:,a]=((x[:,a]+d).clip(-32,31)%128).astype('u1')
        groups.extend([[j] for j in a])
    step=signed(trial)-x
    predicted=-step*(g+h*step)
    gain=np.stack([predicted[:,v].sum(1) for v in groups],axis=1)
    return trial,gain,groups
def bestblock(q,trial,gain,groups,limit=350):
    block=gain.argmax(1);value=gain.max(1);loc=np.flatnonzero(value>1e-18)
    loc=loc[np.argsort(-value[loc])[:limit]]
    alt=q[loc].copy()
    for j in np.unique(block[loc]):
        sel=np.flatnonzero(block[loc]==j); idx=groups[j]
        alt[sel[:,None],idx]=trial[loc[sel,None],idx]
    return loc,alt
def greedy(q,loc,turns,u,w,tree,y,res):
    # Exact per-row residual Gram interactions, one projector move per row per sweep.
    n=len(loc)
    if not n:return q,0,0.
    z=q.copy(); d=proj(decode(turns,tree))-proj(u[loc])
    C=np.zeros((n,len(w),w.shape[2]))
    C[np.arange(n),loc//w.shape[1]]=w.reshape(-1,w.shape[2])[loc]
    C=C.reshape(n,-1)
    a=C@y;cc=C@C.T;aa=a@a.T;ad=a@d.T;dd=d@d.T
    rd=res@d.T;dr=d@rd
    lin=np.einsum("ij,ji->i",a,rd);mu=cc.diagonal();norm=dd.diagonal()
    active=np.ones(n,bool);total=0.
    while np.any(active):
        r=ad.diagonal();f=4*lin+2*mu*dr.diagonal()+2*aa.diagonal()*norm+2*r*r+4*mu*r*norm+mu**2*norm**2
        f[~active]=np.inf;j=f.argmin()
        if f[j]>=-1.e-16:break
        total+=f[j];active[j]=False
        z[loc[j]]=turns[j]
        b=dd[j];s=ad[j].copy();t=ad[:,j].copy();cross=cc[:,j]
        lin+=aa[:,j]*b+t*(s+mu[j]*b)
        dr+=np.outer(s,b)+np.outer(b,s+mu[j]*b)
        lin+=cross*dr[j]
        aa+=np.outer(t,cross)+np.outer(cross,t+norm[j]*cross)
        ad+=np.outer(cross,b)
    return z,int((~active).sum()),float(total)
def one_repair(q,H,tree,plans,rounds=12):
    rows=decode(q,tree);er,ev,V,val,perm=matched(H,rows)
    err=np.vdot(er,er)
    for it in range(rounds):
        g,h=prices1(q,H,tree)
        trial,gain,groups=trial_groups(q,g,h,plans,1.005,0)
        loc,alt=bestblock(q,trial,gain,groups,76)
        if not len(loc):break
        v=decode(alt,tree);old=err
        for j,k in enumerate(loc):
            a=rows[k].copy();rows[k]=v[j]
            er=matched(H,rows)[0];f=np.vdot(er,er)
            if f<err-1.e-14:q[k]=alt[j];err=f
            else:rows[k]=a
        if err>=old-1.e-12:break
    check(q,plans,0)
    return q,rows,np.sqrt(err)*1e3
def prices1(q,H,edges):
    rows=decode(q,edges);err,_,_,vals,_=matched(H,rows)
    g,amp=chart_gradient(q,edges,vals[:,None]*(rows@err))
    return g/STEP,.5*(amp*vals[:,None])**2
