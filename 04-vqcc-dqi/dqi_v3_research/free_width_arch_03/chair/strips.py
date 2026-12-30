# SPDX-License-Identifier: Apache-2.0
"""Eliminate high row updates until the end of each block. One transfer
matrix from the final row jets is used for both row restoration and the
affine residual. Branches and arithmetic scratch are classical in this test."""
from common import *
from exchange import group_head
PLAN=(22,27,31,35)
def peel(a,b,h,t):
    # The normalized pair A,zB through degrees 2t-1,2t suffices.
    n=2*(t-h);rho=I[b[h-1]]
    assert rho.all() and not b[:h-1].any()
    d=mul(b[h-1:2*t],rho)
    alpha=series(a[:h+1],d,h+1)
    assert len(d)==2*t-h+1
    top=prod(d,alpha)[:n+h+1]^a[:n+h+1]
    assert not top[:h+1].any()
    return d[:n],mul(top[h+1:],I[rho]),alpha,rho
def matrix(a,b,t):
    # No old Q, old D, E or quotient labels. All four entries are padded
    # to degree t in ascending z order. The returned M satisfies det M=z^(2t).
    n=a.shape[1]
    if t==0:
        u=homogeneous(n);z=blank(1,n)
        return u,z,z,u
    assert len(a)>=2*t and len(b)>=2*t
    a,b=a[:2*t],b[:2*t]
    out=[blank(t+1,n) for _ in range(4)]
    for s,sel in groups(first(b)):
        h=s+1;assert h<=t
        d,q,alpha,rho=peel(a[:,sel],b[:,sel],h,t)
        A,B,C,D=matrix(d,q,t-h)
        for k,r in enumerate((prod(alpha,A)^sh(mul(C,rho),h),
                              prod(alpha,B)^sh(mul(D,rho),h),
                              sh(mul(A,I[rho]),h),sh(mul(B,I[rho]),h))):
            out[k][:,sel]=r
    x,y,v,w=out
    determinant=prod(x,w)^prod(y,v)
    assert not determinant[:-1].any() and np.all(determinant[-1]==1)
    assert not y[0].any() and not v[0].any() and (x[0]==1).all()
    return tuple(out)
def apply(M,X,Y):
    a,b,c,d=M
    return prod(a,X)^prod(b,Y),prod(c,X)^prod(d,Y)
def det_inverse(M):
    a,b,c,d=M
    return d,b,c,a
def lift_rows(d,q,k,M):
    # d and q are the small row outputs. k is the count of delayed
    # coefficients in each polynomial. Inputs for the postponed action
    # occupy the last k words of each row. Overlap is exactly t words.
    t=len(M[0])-1
    J=len(q)-k-t
    X=d[-k:];Y=q[-k:]
    f,g=apply(M,X,Y)
    d[J+1:J+t+1]^=f[:t];q[J:J+t]^=g[:t]
    d[-k:]=f[t:];q[-k:]=g[t:]
    return d,q
def lower_rows(d,q,k,M):
    t=len(M[0])-1;J=len(q)-k-t
    rev=[x[::-1] for x in det_inverse(M)]
    f,g=apply(rev,d[-k:][::-1],q[-k:][::-1])
    X=f[:k][::-1];Y=g[:k][::-1]
    f,g=apply(M,X,Y)
    eq(f[t:],d[-k:]);eq(g[t:],q[-k:])
    d[J+1:J+t+1]^=f[:t];q[J:J+t]^=g[:t]
    d[-k:]=X;q[-k:]=Y
    return d,q
def restore(M,A,B):
    # Since det M=z^(2t), the old rows are the high part of adj(M)*(A,zB).
    t=len(M[0])-1
    d,zq=apply(det_inverse(M),A,sh(B,1))
    assert not d[:2*t].any() and not zq[:2*t+1].any()
    d=d[2*t:];q=zq[2*t+1:]
    assert (d[0]==1).all() and len(d)==len(q)+1
    return d,q
def move(M,A,B,T,back=False):
    # The erased 2t words H = u/A. u=M[0,1]/z. This whole function has
    # only current parent rows and tail as inputs. Recover original D as
    # a nonlinear function of them. There is no series F.
    t=len(M[0])-1
    D,Q=restore(M,A,B)
    H=series(M[1][1:],A,2*t)
    if not len(T):return T,D,Q,H
    Z=cut(prod(A,H)[2*t:],len(T))
    if back:return series(prod(D,T)[:len(T)]^Z,A,len(T)),D,Q,H
    return series(prod(A,T)[:len(T)]^Z,D,len(T)),D,Q,H
def encode(d,q,e,b,stats,policy=None):
    # The calls grouped here have the same m. Output degree may vary.
    m=len(q);tmax=b-m;length=len(e);n=e.shape[1]
    width=min(m,2*tmax-1);k=m-width
    if policy is not None:k=policy.skip(m,tmax);width=m-k
    assert 0<2*tmax<=len(e)
    x,live=group_head(d[:width+1],q[:width],e[:2*tmax])
    out=join(d,q,e)
    for t,sel in groups(live-width):
        if not t:continue
        pos=np.arange(n)[sel];ns=len(pos)
        a,beta,v=unpack(x[:,sel],width+t)
        assert len(beta)==width+t
        if not k:
            # For m small use the ordinary step equations directly to finish
            # this block only. Inverse must not assume a matrix jet then.
            allrows,level=group_until(d[:,sel],q[:,sel],e[:,sel],m+t)
            eq(level,np.full(ns,m+t,np.int32))
            A,B,V=unpack(allrows,m+t)
            eq(A,a);eq(B,beta);eq(V[:len(v)],v)
            stats['untrimmed']+=ns
        else:
            assert width>=2*t-1
            mat=matrix(a,beta,t)
            D=np.vstack((a,d[width+1:,sel]));Q=np.vstack((beta,q[width:,sel]))
            A,B=lift_rows(D,Q,k,mat) if policy is None else policy.action(D,Q,k,mat,False)
            # The exact same matrix is determined after writing the overlap.
            mat2=matrix(A,B,t)
            for i,j in zip(mat,mat2):eq(i,j)
            V,old_d,old_q,H=move(mat2,A,B,e[2*t:,sel])
            eq(old_d,d[:,sel]);eq(old_q,q[:,sel]);eq(H,e[:2*t,sel])
            eq(V[:len(v)],v)
            stats['deferred_blocks']+=ns
            stats['deferred_words']+=2*k*ns
            stats['max_delay_per_row']=max(stats['max_delay_per_row'],k)
            stats['matrix_'+str(t)]+=ns
            stats['lead_vanishes']+=pop(mat[0][-1]==0)
            stats['delayed_jump']+=pop(e[0,sel]==0)
        out[:,sel]=join(A,B,V)
    return out,live+k
def group_until(d,q,e,stop):
    m=len(q);x=join(d,q,e)
    level=np.full(e.shape[1],m,np.int32)
    for j in range(m,stop):
        ids=np.flatnonzero(level==j)
        if not len(ids):continue
        a,b,y=unpack(x[:,ids],j)
        for s,sel in groups(first(y)):
            h=s+1;assert j+h<=stop
            x[:,ids[sel]]=join(*push(a[:,sel],b[:,sel],y[:,sel],h))
            level[ids[sel]]=j+h
    return x,level
def previous(A,B,stop):
    # Determine the previous degree without high-tail data. A reference
    # walk on the two available rows only, not a forward history.
    n=A.shape[1];m=len(B);level=np.full(n,m,np.int32)
    queue=[(np.arange(n),A,B)]
    while queue:
        ids,a,b=queue.pop()
        j=len(b)
        if j<=stop:
            level[ids]=j;continue
        for s,sel in groups(first(b)):
            h=s+1
            if j-h<=stop:
                level[ids[sel]]=j-h;continue
            u,v,_=pop_step(a[:,sel],b[:,sel],blank(0,len(ids[sel])),h)
            queue.append((ids[sel],u,v))
    return level
def decode(A,B,V,stop,bound,policy=None):
    n=A.shape[1];k=len(B)
    original=previous(A,B,stop)
    restored=blank(70,n)
    for m,sel in groups(original):
        t=k-m;L=min(m,2*(bound-m)-1);skip=m-L
        a,b,v=A[:,sel],B[:,sel],V[:,sel]
        if policy is not None:skip=policy.skip(m,bound-m);L=m-skip
        if not skip:
            restored[:,sel]=undo_until(a,b,v,m)
            continue
        M=matrix(a,b,t)
        T,d,q,H=move(M,a,b,v,True)
        y,z=lower_rows(a.copy(),b.copy(),skip,M) if policy is None else policy.action(a.copy(),b.copy(),skip,M,True)
        eq(y[-skip:],d[L+1:]);eq(z[-skip:],q[L:])
        # Invert the small normalized row state only, with the original
        # input recovered from the same t positions, not from parent history.
        short=undo_until(y[:-skip],z[:-skip],v[:0],L)
        D,Q,h=unpack(short,L)
        eq(D,d[:L+1]);eq(Q,q[:L]);eq(h,H)
        restored[:,sel]=join(d,q,np.vstack((H,T)))
    return restored,original
def undo_until(A,B,V,stop):
    n=A.shape[1]
    w=blank(2*len(B)+len(V),n)
    stack=[(np.arange(n),A,B,V)]
    while stack:
        ids,a,b,v=stack.pop()
        if len(b)==stop:
            w[:2*stop:2,ids]=a[1:];w[1:2*stop:2,ids]=b;w[2*stop:,ids]=v
        else:
            assert len(b)>stop
            for s,i in groups(first(b)):
                stack.append((ids[i],*pop_step(a[:,i],b[:,i],v[:,i],s+1)))
    return w
def full(s,plan,stats,policy=None):
    init=blank(70,s.shape[1]);lev=np.full(s.shape[1],-1,np.int32)
    for ids,_,d,_,q,e in packets(s):
        init[:,ids]=join(d,q,e);lev[ids]=len(q)
    z=init.copy();live=lev.copy()
    for b in plan:
        for m,sel in groups(live.copy()):
            x,nextlev=encode(*unpack(z[:,sel],m),b,stats,policy)
            z[:,sel]=x;live[sel]=nextlev
    final=z.copy();levels=degree_code(z);eq(live,levels)
    for s0,b in reversed(list(zip((18,)+tuple(plan[:-1]),plan))):
        for m,sel in groups(levels.copy()):
            if m<=s0:continue
            x,prev=decode(*unpack(z[:,sel],m),s0,b,policy)
            z[:,sel]=x;levels[sel]=prev
    eq(z,init);eq(levels,lev)
    return init,final
def test(src,plan,policy=None):
    ht=Hs('frame_sha','final_DQ_sha');stats=collections.Counter()
    for pos,s in pieces(src,4096):
        x,z=full(s,plan,stats,policy)
        ht['frame_sha'].update(canonical_bytes(x))
        ht['final_DQ_sha'].update(canonical_bytes(z))
        if not pos:print('VERIFIED delayed strips',len(src),dict(stats),flush=True)
    return dict(rows=len(src),stats=dict(stats),**hexes(ht),state_errors=0,reverse_errors=0)
def main():
    src=source()
    x=test(extras(),PLAN);y=test(small(src),PLAN)
    if '--fast' in sys.argv:return
    ref=receipt('sweep')['VERIFIED']
    for k,obj in [('local',y),('designed',x)]:
        for a in ('rows','frame_sha','final_DQ_sha'):assert obj[a]==ref[k][a]
    print('VERIFIED oracles',x,y,flush=True)
    done3('strips',dict(source_hash=sha(src),weighted=102400,historical=14,designed=x,local=y,plan=PLAN,
        boundary_words=70,history_words=0,full_F_words=0,scope='Word operations plus explicitly unpriced matrix extraction and overlapping coefficient arrays.'),
        dict(peak_Q=None,HMR=None,net_saving=None,new_score=None,charged_T=None,build=False))
if __name__=='__main__':main()
