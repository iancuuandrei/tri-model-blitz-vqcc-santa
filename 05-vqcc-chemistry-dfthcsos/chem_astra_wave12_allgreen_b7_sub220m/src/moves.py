# SPDX-License-Identifier: Apache-2.0
"""Whole-row tree beam and projected Gauss-Newton multi-word proposals."""
from weights import *
from itertools import combinations

def dotrow(x,y):return (x*y).sum(-1,True)
def proj(v,u):return v-dotrow(v,u)*u
def tree_beam(T,E,grid=None):
    """Two retained subtree scores, both adjacent words per child pair.
    A negative incoming sign is equivalent to changing the local phase.
    """
    seq=[]
    stack={j:T[...,j,None] for j in range(n)}
    for idx0,(p,r) in enumerate(reversed(E)):
        a,b=stack[p],stack.pop(r)
        l,h=a.size(-1),b.size(-1)
        x=a.repeat_interleave(h,dim=-1)
        y=b.repeat(*([1]*(b.ndim-1)),l)
        theta=t.atan2(y,x)/unit
        if grid is None:
            choices=t.stack([theta.floor(),theta.floor()+1],-1)
        else:
            stride,origin=grid
            j=n-2-idx0
            s=stride[j]; o=origin[:,j,None,None]
            floor=((theta-o)/s).floor()*s+o
            choices=t.stack([floor,floor+s],-1)
        score=x[...,None]*t.cos(choices*unit)+y[...,None]*t.sin(choices*unit)
        # Discard branches that differ only below an exactly null parent.
        best=score.flatten(-2).amax(-1,True)
        idx=score.flatten(-2).argmax(-1,True)
        alt=t.where(score.flatten(-2)<best-1.e-13,score.flatten(-2),-t.inf)
        nxt=alt.argmax(-1,True)
        nxt=t.where(t.isfinite(alt.amax(-1,True)),nxt,idx)
        ids=t.cat([idx,nxt],-1)
        stack[p]=score.flatten(-2).gather(-1,ids)
        seq.append((choices.flatten(-2).gather(-1,ids),ids//(2*h),(ids//2)%h))
    sel={0:t.arange(2,device=device).expand_as(stack[0])}
    res=[]
    for (p,r),(w,i,j) in zip(E,seq[::-1]):
        k=sel[p]
        res.append(w.gather(-1,k))
        sel[p]=i.gather(-1,k)
        sel[r]=j.gather(-1,k)
    return t.stack(res,-1)%128
def proposal(q,W,E,M,top=5,round_id=0,stride=None):
    # Work in fp64 up to cancellation in the small residual.
    tab=Table(gpu(M,F64),E,gpu(W,F64),gpu(q,F64))
    U,Z,Y,R=tab.residual()
    nr,b,c=W.shape;m=nr*b
    v=U.view(nr,b,n)
    A=(tab.w@Y)
    G=Z@Z.mT
    # Inner-group LS eliminates all projection components of d(uu^T).
    eye=t.eye(b,device=device,dtype=F64)
    damp=.003 if round_id%2 else .0003
    Gi=t.linalg.inv(G+eye*damp)
    H=A@R
    H=H-((H@Z.mT)@Gi)@Z
    mu=dotrow(A,A).view(m,1)
    g=proj((tab.unpack(H)@U[...,None]).squeeze(-1),U)
    # J_i has columns 2 (v_i dot v_j) v_j. Solve the projected normal
    # equation for a tangent displacement, keeping a small trust ridge.
    vo=v.float()
    J=2*(vo@vo.mT)[...,None]*vo[:,None]
    J=J-dotrow(J,vo[:,:,None])*vo[:,:,None]
    K=(J.mT@(Gi.float()[:,None]@J)).reshape(m,n,n)
    eyeN=t.eye(n,device=device,dtype=t.float32)
    F=(1.04*eyeN-.5*K)
    dv=t.linalg.solve_ex(F,(-g/mu.clamp_min(1e-14)).float().unsqueeze(-1))[0].squeeze(-1).double()
    dv=proj(dv,U)
    dv=dv/(dv.norm(dim=-1,keepdim=True)/.12).clamp_min(1.)
    # Beam candidates may change the whole row. Multipliers explore
    # the trust-region boundary and quantization cells just past it.
    alphas=gpu([.70,1.0,1.46,2.4],F64)
    targets=U[:,None]+dv[:,None]*alphas[:,None]
    step=None if stride is None else gpu(stride,F64)
    grid=None if step is None else (step,tab.q%step)
    beams=tree_beam(targets,E,grid).reshape(m,-1,n-1)
    # Derivative in an orthogonal tangent basis for all single moves.
    a=tab.q*unit;co=a.cos();si=a.sin()
    inc=t.zeros_like(U);inc[:,0]=1.
    d=t.empty_like(a)
    for k,(p,r) in enumerate(E):
        d[:,k]=inc[:,p]
        inc[:,r]=inc[:,p]*si[:,k];inc[:,p]*=co[:,k]
    back=t.stack((g,dv),1)
    sl=t.empty((m,2,n-1),device=device,dtype=F64)
    for k in reversed(range(n-1)):
        p,r=E[k];x,y=back[:,:,p],back[:,:,r]
        sl[:,:,k]=co[:,k,None]*y-si[:,k,None]*x
        x.copy_(co[:,k,None]*x+si[:,k,None]*y)
    speed=d*unit if step is None else d*unit*step
    direction=t.sign(-sl[:,0]*speed)
    est=mu*speed.square()-2*(sl[:,0]*speed).abs()
    est=t.where(speed.abs()>1.e-9,est,t.inf)
    idx=est.topk(top,largest=False).indices
    moves=t.zeros((m,top,n-1),device=device,dtype=F64)
    moves.scatter_(2,idx[...,None],direction.gather(1,idx)[...,None])
    if step is not None:moves*=step
    pairs=list(combinations(range(top),2))
    ia,ib=zip(*pairs)
    edits=t.cat([moves,moves[:,list(ia)]+moves[:,list(ib)],moves[:,list(ia)]-moves[:,list(ib)]],1)
    props=t.cat((beams,(tab.q[:,None]+edits)%128),1)
    # Candidate P'=(I+T)P + D. The Sherman-Morrison update to W
    # replaces dP by D/(1+T_ii) in the exact rank-two error formula.
    del K,J,F,H,sl,dv,targets,back
    vals=[];wh=[];tj=[]
    af=A.float();rf=R.float();zf=Z.float();gf=Gi.float()
    ix=tab.a
    for r in range(nr):
        s=slice(r*b,(r+1)*b)
        x=tab.decode(props[s]).float()
        dP=t.index_select((x[...,None]*x[...,None,:]).flatten(-2),-1,ix)*tab.fac.float()-zf[r,:,None]
        T=(dP@zf[r].T)@gf[r]
        Tii=T.diagonal(dim1=0,dim2=2).T
        dd=(dP-T@zf[r])/(1+Tii[...,None]).clamp_min(.1)
        l=dot(tab.w[r],tab.w[r]).float()
        h=af[r,:,None]+.5*l[:,None,None]*dd
        gain=4.*dot(dd@rf,h)+2.*(dot(dd,dd)*dot(h,h)+dot(dd,h)**2)
        gain=t.where((Tii>-.7)&(dot(dd,dd)>1.e-15),gain,t.inf)
        best,col=gain.min(-1)
        vals.append(best);wh.append(col);tj.append(T[t.arange(b,device=device),col])
    vals=t.stack(vals);wh=t.cat(wh);tj=t.stack(tj).double()
    win=props[t.arange(m,device=device),wh]
    Znew=tab.projectors(tab.decode(win)).view(nr,b,-1)
    T=((Znew-Z)@Z.mT)@Gi
    def trial(active):
        W2=t.linalg.solve((eye+T*active[...,None]).mT,tab.w)
        Y2=(W2.mT@t.where(active[...,None],Znew,Z)).flatten(0,1)
        R2=t.addmm(tab.M,Y2.T,Y2,beta=-1.)
        return W2,float(R2.norm())
    # Screen simultaneous interactions, then recompute the full updated
    # residual in double precision before committing the atomic change.
    before=float(R.norm())
    if os.environ.get('SIMPLE')=='1':
        active=vals < -1e-14
        order=t.argsort(vals.flatten())
    else:
        delta=((Znew-Z)-T@Z)/(1+T.diagonal(dim1=-2,dim2=-1)[...,None]).clamp_min(.1)
        half=A+.5*dotrow(tab.w,tab.w)*delta
        dh=delta.view(m,-1).float();bh=half.view(m,-1).float()
        X=dh@bh.T
        P=4*(X*X.T+(dh@dh.T)*(bh@bh.T))
        P.fill_diagonal_(0.)
        corr=cpu(P)
        un=cpu(vals.flatten()).copy()
        gains=un.copy()
        pick=np.zeros(m,bool)
        # Coordinate minimization of the cross terms of the rank-two
        # updates retains compensating moves and removes competing ones.
        inds=[]
        for it in range(3):
            for ii in np.argsort(gains):
                if not np.isfinite(un[ii]):continue
                if pick[ii] and gains[ii]>1e-14:
                    pick[ii]=False
                    gains-=corr[ii]
                elif not pick[ii] and gains[ii]<-1e-14 and un[ii]<0:
                    pick[ii]=True
                    gains+=corr[ii]
        active=gpu(pick.reshape(nr,b),t.bool)
        order=gpu(np.argsort(np.where(pick,un,np.inf)),t.long)
    accepted=None
    for attempt in range(14):
        count=int(active.sum())
        if not count:break
        W2,after=trial(active)
        if after<before-1e-13:
            accepted=active;break
        active=active&(t.argsort(order).reshape_as(vals)<max(1,count//2))
    if accepted is None:return q,W,dict(moves=0,before=before*1000,after=before*1000)
    mask=accepted.flatten()
    rowq=tab.q.clone();rowq[mask]=win[mask]
    ds=(rowq!=tab.q).sum(-1)
    rec=dict(moves=int(mask.sum()),beam=int(((wh<len(alphas)*2)&mask).sum()),paired=int(((wh>=len(alphas)*2+top)&mask).sum()),
            words=int(ds.sum()),multi=int((ds>1).sum()),max_words=int(ds.max()),before=before*1000,after=after*1000)
    return cpu(rowq).astype(np.int64).reshape(q.shape),cpu(W2),rec
def improve(src,dst,rounds,price=1.2e-6,top=5,stride=None):
    M,A,G,D=reference();D=D/np.linalg.norm(D)
    target=M+.00205*np.outer(D,D)
    q,W,E=load_grid(src)
    start=time.monotonic();log=[]
    best=grid_save(dst,q,W,E,M)
    for k in range(rounds):
        original=q
        q,W,rec=proposal(q,W,E,target,top,k,stride)
        if stride is not None:assert not np.any((q-original)%stride)
        if k%2==1 or k==rounds-1 or rec['moves']<5:
            W=refit(q,W,E,target,450 if k!=rounds-1 else 1200,price)
        e=exact(q,W,E,M)
        rec.update(k=k,e2=e,seconds=round(time.monotonic()-start,3),peak=t.cuda.max_memory_reserved())
        print(dst,rec,flush=True)
        log.append(rec)
        if e<best:
            best=grid_save(dst,q,W,E,M)
        Path(dst+'.history.json').write_text(json.dumps(log,indent=2))
        if not rec['moves'] and len(log)>2 and not log[-2]['moves']:break
if __name__=='__main__':
    init()
    for arg in sys.argv[1:]:
        data=arg.split(':')
        improve(*data[:2],int(data[2]),float(data[3]),int(data[4]))
        clear()

