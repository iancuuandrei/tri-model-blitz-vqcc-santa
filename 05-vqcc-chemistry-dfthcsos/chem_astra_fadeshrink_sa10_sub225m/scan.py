# SPDX-License-Identifier: Apache-2.0
"""Transfer a fitted set of Gram rows to different numbers of groups."""
from shrink import *
from fresh import cone_step
def repartition(u,w,R,B,C):
    # First preserve complete columns and contiguous chunks of existing
    # groups. Each column is a sum of projectors on the group's rows.
    R0,B0,C0=w.shape
    M=R0*C0
    mass=np.sum(w**2,axis=1).ravel()
    ids=np.arange(M)
    if R*C<M:ids=np.sort(np.argsort(-mass)[:R*C])
    elif R*C>M:ids=np.r_[ids,np.argsort(-mass)[:R*C-M]]
    copies=np.bincount(ids,minlength=M)
    # Shuffle entire groups by norm to spread the largest squares.
    if R<R0:
        # Fill by balanced cyclic assignment for groups 7 and 8.
        pools=[list(np.where(ids//C0==r)[0]) for r in range(R)]
        rem=list(np.where(ids//C0>=R)[0])
        for p in pools:
            take=C-len(p)
            p.extend(rem[:take]);rem=rem[take:]
        assert not rem
        ids=ids[np.array(pools)]
    else:ids=ids.reshape(R,C)
    v=[];ww=[]
    for group in ids:
        slots=np.unique(group//C0)
        mat=np.zeros((len(slots)*B0,C))
        for k,g in enumerate(group):
            r,l=divmod(g,C0);h=int(np.searchsorted(slots,r))
            mat[h*B0:(h+1)*B0,k]=w[r,:,l]/np.sqrt(copies[g])
        vec=u[slots].reshape(-1,76)
        if len(vec)<B:
            extra=B-len(vec)
            vec=np.vstack([vec,u[(slots[0]+1)%R0,:extra]])
            mat=np.vstack([mat,np.full((extra,C),1e-5)])
        # Keep an overcomplete support before the subsequent smooth fade.
        key=np.sum(mat**2,axis=1)
        keep=np.argsort(-key)[:B]
        sub=vec[keep]
        z=(sub@vec.T)**2
        proj=np.linalg.solve(z[:,keep]+.0001*np.eye(B),z@mat)
        v.append(sub);ww.append(proj)
    return np.array(v),np.array(ww)
def scan():
    M=np.load('reference.npz')['v']
    u,w=loadvw('boost_9_127_48_pos')
    for R,B,C in [(8,118,54),(7,127,62),(15,63,30),(12,79,36),(10,94,43)]:
        key=f'r{R}b{B}c{C}'
        U,W=repartition(u,w,R,B+10,C)
        U,W=relaxfit(U,W,M,key+'-pre',1100)
        U,W=cut(U,W,M,B,C,key,1900,100)
        if R==8:
            cut(U,W,M,111,C,'r8b111c54',1600,100)
        if R==15:
            for c in (29,28,27,26):
                U,W=cut(U,W,M,B,c,f'r15b63c{c}',600,70)
    for B in (122,116,111,105):
        u,w=cone_step(M,u,w,4000 if B in (111,105) else 2000,'deep'+str(B),B,48)
        if B in (111,105):relaxfit(u,w,M,'deepmix'+str(B),3600)
    print('GPU peak',t.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':scan()
