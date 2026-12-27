# SPDX-License-Identifier: Apache-2.0
# Adapted from Wave 12 moves.py and compressed.py by V2-APEX contributors.
"""Projected row beams and smooth-tax compensated rank-two updates."""
from itertools import combinations
import json
from apex import digest, N
from apex import (np,t,STEP as unit,N as n,I,J,SC as fac,F64,
                  BETA,gpu,cpu)
from quantize import locked_candidate
device="cuda"

def norm(u):
    return u/t.linalg.vector_norm(u,dim=-1,keepdim=True)

def tax(w):
    ell=(w*w+1.e-8).sqrt().sum(-2)
    return .5*(ell.square()-w.sum(-2).square()).sum(-1)

def dot(x,y):return (x*y).sum(-1)
class Table:
    def __init__(self,M,E,W,Q,bits=7):
        self.mod=1<<bits
        self.unit=2*np.pi/self.mod
        self.M=M
        self.E=E
        self.r,self.b,self.c=W.shape
        self.m=self.r*self.b
        self.w=W
        self.q=Q.reshape(self.m,n-1)
        self.i=gpu(I,t.long);self.j=gpu(J,t.long)
        self.a=self.i*n+self.j
        self.fac=gpu(fac,F64)
        ids=np.zeros((n,n),np.int64)
        ids[I,J]=ids[J,I]=np.arange(len(I))
        self.iu=gpu(ids.flatten(),t.long)
    def decode(self,q):
        angle=q*(self.unit)
        co=angle.cos();si=angle.sin()
        # The expressions above should never perform the angle arithmetic in fp32.
        assert co.dtype==F64
        u=q.new_zeros((*q.shape[:-1],n))
        u[...,0]=1.
        for k,(p,r) in enumerate(self.E):
            u[...,r]=u[...,p]*si[...,k]
            u[...,p].mul_(co[...,k])
        return norm(u)
    def projectors(self,u):
        return t.index_select(u,-1,self.i)*t.index_select(u,-1,self.j)*self.fac
    def unpack(self,p):
        return t.index_select(p/self.fac,-1,self.iu).view(-1,n,n)
    def residual(self):
        U=self.decode(self.q)
        Z=self.projectors(U).view(self.r,self.b,-1)
        Y=self.w.mT@Z
        v=Y.flatten(0,1)
        E=t.addmm(self.M,v.T,v,beta=-1.)
        return U,Z,Y,E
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
def proposal(q,W,E,M,top=6,round_id=0,stride=None):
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

    # Minimize a priced merit at each row. T determines the compensation
    # to the other coefficients in the group. For T=0 this also screens
    # unmodified weights. Keep the candidate only on a full FP64 check.
    before=float(R.square().sum())
    base_tax=tax(tab.w)
    base_merit=.25*before+BETA*float(base_tax.sum())
    af,rf,zf,gf=A.float(),R.float(),Z.float(),Gi.float()
    row=t.arange(b,device=device)
    score,chosen,updates=[],[],[]
    for group in range(nr):
        ss=slice(group*b,(group+1)*b)
        x=tab.decode(props[ss]).float()
        dP=t.index_select((x[...,None]*x[...,None,:]).flatten(-2),-1,tab.a)*tab.fac.float()-zf[group,:,None]
        weights=tab.w[group]
        delta=(dP@zf[group].T)@gf[group]
        l=dot(weights,weights).float()
        best=t.full((b,),t.inf,device=device,dtype=F64)
        arg=t.zeros((b,),device=device,dtype=t.long)
        saved=t.zeros_like(delta[:,0])
        for amount in (0.,.60,1.):
            adjust=delta*amount
            diag=adjust.diagonal(dim1=0,dim2=2).T
            denom=(1.+diag[...,None]).clamp_min(.1)
            dd=(dP-adjust@zf[group])/denom
            half=af[group,:,None]+.5*l[:,None,None]*dd
            change=dot(dd@rf,half)+.5*(dot(dd,dd)*dot(half,half)+dot(dd,half)**2)
            objective=change.double()
            if amount:
                # The exact smooth tax is a sum over columns. Small blocks
                # bound scratch space for the [row,choice,B,C] tensor.
                for k in range(0,props.shape[1],6):
                    part=(adjust[:,k:k+6]/denom[:,k:k+6]).double()
                    modified=weights[None,None]-part[...,None]*weights[:,None,None,:]
                    objective[:,k:k+6]+=BETA*(tax(modified)-base_tax[group])
                    del modified
            objective.masked_fill_((diag<-.7)|(dot(dd,dd)<1.e-16),t.inf)
            value,idn=objective.min(-1)
            select=value<best
            arg=t.where(select,idn,arg)
            saved=t.where(select[:,None],adjust[row,idn],saved)
            best=t.minimum(value,best)
        score.append(best)
        chosen.append(arg)
        updates.append(saved)
    T=t.stack(updates).double()
    values=t.stack(score).flatten()
    choose=t.cat(chosen)
    indices=t.arange(m,device=device)
    win=props[indices,choose]
    Znew=tab.projectors(tab.decode(win)).view(nr,b,-1)
    # Account for the exact cross terms between independent rank-two
    # edits. Recheck chosen sets even when they share a support.
    dd=((Znew-Z)-T@Z)/(1.+T.diagonal(dim1=-2,dim2=-1)[...,None]).clamp_min(.1)
    half=A+.5*dotrow(tab.w,tab.w)*dd
    dh,bh=dd.view(m,-1).float(),half.view(m,-1).float()
    cross=dh@bh.T
    corr=cpu((cross*cross.T+(dh@dh.T)*(bh@bh.T)).fill_diagonal_(0))
    un=cpu(values)
    gain=un.copy()
    pick=np.zeros(m,bool)
    candidates=np.flatnonzero(un< -1.e-15)
    for _ in range(4):
        for ii in candidates[np.argsort(gain[candidates])]:
            if pick[ii] and gain[ii]>0.:
                pick[ii]=False
                gain-=corr[ii]
            elif not pick[ii] and gain[ii]< -1.e-15:
                pick[ii]=True
                gain+=corr[ii]
    active=np.flatnonzero(pick)
    active=active[np.argsort(un[active])]
    while len(active):
        use=t.zeros(m,device=device,dtype=t.bool)
        use[gpu(active,t.long)]=True
        mask=use.reshape(nr,b,1)
        w2=t.linalg.solve((eye+T*mask).mT,tab.w)
        yy=(w2.mT@t.where(mask,Znew,Z)).flatten(0,1)
        exact=t.addmm(tab.M,yy.T,yy,beta=-1.)
        after=float(exact.square().sum())
        merit=.25*after+BETA*float(tax(w2).sum())
        if merit<base_merit and after<before:
            newq=t.where(use[:,None],win,tab.q)
            stats=dict(moves=len(active),words=int((newq!=tab.q).sum()),
                       beams=int(((choose<len(alphas)*2)&use).sum()),
                       pairs=int(((choose>=len(alphas)*2+top)&use).sum()),
                       before=1000*np.sqrt(before),after=1000*np.sqrt(after),
                       merit_before=base_merit,merit_after=merit)
            return cpu(newq).astype("u1"),cpu(w2),stats
        active=active[:len(active)//2]
    return q,W,dict(moves=0,before=1000*np.sqrt(before))


def accelerate(eng,start):
    """Beam edits retain beta in local scores, aggregate checks and refits."""
    # Retain the best verified grid across the two schedules. Require
    # a receipt and the parent hash pinned at the start of this run.
    if eng.log.path.name.endswith("_wide"):
        events=map(json.loads,(eng.log.path/"events.jsonl").read_text().splitlines())
        info=next(e for e in events if e["tag"]=="input")
        if info["error_mHa"]<start[2]["e2_mHa"]:
            src=eng.log.path.parent/info["parent"]/"candidates"/info["parent_stage"]/"candidate.npz"
            assert digest(src)==info["parent_sha256"]
            with np.load(src,allow_pickle=False) as z:
                assert np.array_equal(eng.edges,z["tree_edges"])
                start=z["angle_words"][N:],z["W"],dict(e2_mHa=info["error_mHa"])
            eng.log("retain_parent",stage=True,e2_mHa=info["error_mHa"],sha256=info["parent_sha256"])
    q,w,vals=start
    top=start
    stale=0
    for k in range(9):
        q,w,stats=proposal(q,w,eng.edges,eng.raw.target,top=5+(k%2),round_id=k)
        eng.log("compensated",round=k+1,**stats)
        if not stats["moves"]:
            stale+=1
            if stale>=2:
                break
            continue
        stale=0
        th=q.astype(float)*unit
        _,w,_=eng.solve(th,w,250,"compensated_refit",locked=np.ones_like(q,dtype=bool))
        candidate=locked_candidate(eng,th,w,f"pairs_beam_{k+1}",**stats)
        if candidate[2]["e2_mHa"]<top[2]["e2_mHa"]:
            top=candidate
        elif k>=2:
            break
    return top
