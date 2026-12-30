# Modified for #164: repaired lock import and smaller proposal chunks. Originally #113 portable execution. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Shortlist single and paired edits in the angular Schur metric.
Exact finite rank-two residual tests with optional weight compensation.
"""
from v9_lock_repaired import *
def local_moves(q,grad,H,forbid,mode=0):
    # Evaluate all signed singles and all distinct +/-1 pairs in the
    # local quadratic. Include +/-2 singles on every sweep.
    diag=H.diagonal(dim1=-2,dim2=-1)
    sg=gpu([1.,-1.,2.,-2.])[None,:,None]
    v=sg*grad[:,None]+sg.square()*diag[:,None]
    v.masked_fill_(forbid[:,None],1.e8)
    best=v.flatten(1).topk(6,largest=False).indices
    a=t.arange(len(q),device=q.device)[:,None]
    step=sg.flatten()
    x=q[:,None,:].expand(-1,6,75).clone()
    x.scatter_add_(2,(best%75).unsqueeze(-1),step[best//75].unsqueeze(-1))
    results=[x]
    mask=t.triu(t.ones((75,75),device=q.device,dtype=t.bool))
    for k in range(2):
        for j in range(2):
            pair=v[:,k,:,None]+v[:,j,None,:]+(2 if j==k else -2)*H
            pair.masked_fill_(mask,1.e8)
            ix=pair.flatten(1).topk(3,largest=False).indices
            y=q[:,None,:].expand(-1,3,75).clone()
            y.scatter_add_(2,(ix//75).unsqueeze(-1),step[k].expand(len(q),3,1))
            y.scatter_add_(2,(ix%75).unsqueeze(-1),step[j].expand(len(q),3,1))
            results.append(y)
    return t.cat(results,1)
def exact_score(E,p,w,Y,pt,coef,inv,compensate):
    # pt is the new projector. d has one candidate axis for each ray.
    r,b,c=w.shape
    d=pt-p[:,:,None,:]
    if compensate:
        # Keep the projection of Y onto the original group span constant
        # by a rank-one inverse. This step is exact for a single move.
        v=(d.flatten(1,2)@p.mT)@inv
        den=1.+v.view(r,b,-1,b).diagonal(dim1=1,dim2=3).transpose(1,2)
        d=((d.flatten(1,2)-v@p).view_as(d))/den[:,:,:,None].clamp_min(.05)
    a=w@Y
    # The quadratic residual term is evaluated in FP32, remaining
    # contractions FP64. Full FP64 descent is checked after the batch.
    dr=(d.float().view(-1,D)@E.float()).view_as(d).double()
    lin=(dr*a[:,:,None]).sum(-1)
    mu=w.square().sum(-1,True)
    h=a.square().sum(-1,True)
    ab=(d*a[:,:,None]).sum(-1)
    dd=d.square().sum(-1)
    return 4*lin+2*mu*(dr*d).sum(-1)+2*h*dd+2*(ab+mu*dd).square()-(mu*dd).square()
class Grid:
    def __init__(self,p,q,w,ed):
        self.p=p
        self.ed=ed
        self.chart=Chart(ed)
        self.r,self.b,self.c=w.shape
        self.q,self.w=gpu(q),gpu(w)
        self.forbid=t.zeros_like(self.q,dtype=t.bool)
        self.refresh()
    def refresh(self):
        self.u,self.aux=self.chart.forward(self.q*STEP)
        self.P=self.p.project(self.u).view(self.r,self.b,D)
        self.Y=self.w.mT@self.P
        y=self.Y.view(-1,D)
        self.E=t.addmm(self.p.target,y.T,y,beta=-1.)
        self.cost=float(self.E.square().sum())
    def propose(self,comp):
        r,b,c=self.w.shape
        u,w=self.u,self.w
        U=u.view(r,b,N)
        J=basis(self.q*STEP,self.ed)*self.aux[0][:,:,None]
        K=U@U.mT
        inv=gpu(np.linalg.inv(cpu(K.square())))
        g=(self.Y.view(-1,D)@self.E).view(r,c,D)
        a=w@self.Y
        mu=a.square().sum(-1)
        gp=w@g
        if comp:gp-=(gp@self.P.mT)@inv@self.P
        gu=2*((gp*self.p.s).index_select(-1,self.p.sym.flatten()).view(-1,N,N)@u[:,:,None])
        gt=(J@gu).squeeze(-1)*(4*STEP)
        if comp:
            cross=2*(J.view(r,b,75,N)@U.mT[:,None])*K[:,:,None,:]
            sub=((cross@inv[:,None])@cross.mT).view(-1,75,75)
        else:sub=0.
        H=(2*J@J.mT-sub)*mu.view(-1,1,1)*2*STEP**2
        trial=local_moves(self.q,gt,H,self.forbid)
        if getattr(self,"canonical",False):
            mid=getattr(self,'mid',t.zeros_like(self.q))[:,None]
            signed=(trial-mid+64).remainder(128)-64
            trial=t.where(self.forbid[:,None],self.q[:,None],mid+signed.clamp(-32,31))
        best=[];changes=[]
        rows=trial.view(r,b,-1,75)
        for i in range(0,trial.shape[1],2):
            z=rows[:,:,i:i+2].contiguous()
            u1=self.chart.forward(z.reshape(-1,75)*STEP)[0]
            pp=self.p.project(u1).reshape(r,b,-1,D)
            f=exact_score(self.E,self.P,w,self.Y,pp,None,inv,comp)
            changes.append(f)
        score,ix=t.cat(changes,-1).reshape(-1,trial.shape[1]).min(-1)
        trial=trial[t.arange(len(self.q),device=u.device),ix]
        return trial,score,inv
    def sweep(self,comp):
        trial,score,inv=self.propose(comp)
        q0,w0,cost=self.q,self.w,self.cost
        sort=t.argsort(score)
        n=int((score<-1.e-16).sum())
        if not n:return 0,0.
        while n:
            q=q0.clone()
            ix=sort[:n]
            q[ix]=trial[ix]
            u=self.chart.forward(q*STEP)[0]
            P=self.p.project(u).view_as(self.P)
            if comp:
                A=(P@self.P.mT)@inv
                w=t.linalg.solve_ex(A.mT,w0)[0]
            else:w=w0
            y=(w.mT@P).view(-1,D)
            e=t.addmm(self.p.target,y.T,y,beta=-1.)
            val=float(e.square().sum())
            if val<cost-1e-17 and val<=cost+.08*float(score[ix].sum()):
                self.q,self.w=q,w
                self.refresh()
                return n,(cost-val)*1e6
            n//=2
        return 0,0.
    def summary(self):
        u=cpu(self.u).reshape(self.r,self.b,N)
        w,o,m=self.p.chem.correct(u,cpu(self.w),iterations=480,spin=65)
        return dict(e2=self.p.error(gpu(u),gpu(w)),raw=self.p.error(gpu(u),self.w),tilted=1000*math.sqrt(self.cost),**m)
    def refit(self,num,fraction=1.):
        x=covariance(cpu(self.u).reshape(self.r,self.b,N),cpu(self.w),self.c,self.p.target,num)
        self.w=self.w+fraction*(gpu(x)-self.w)
        self.refresh()
    def checkpoint(self,name):
        tmp=ROOT/'runs'/f'{name}.tmp.npz'
        np.savez(tmp,q=np.rint(cpu(self.q)).astype(int).astype('u1')%128,w=cpu(self.w),edges=self.ed)
        tmp.replace(ROOT/'runs'/f'{name}.npz')
    def descent(self,name,rounds=5):
        zero=clock()
        log('before',tag=name,**self.summary())
        self.checkpoint(name+'0')
        for j in range(rounds):
            if j:self.refit(4,.25 if j==1 else .8)
            moves=[]
            for it in range(6):
                m,d=self.sweep((j+it)%2==1)
                moves.append([m,d])
                if it>1 and sum(v[0] for v in moves[-2:])==0:break
            self.checkpoint(name+str(j+1))
            log('grid',tag=name,j=j+1,elapsed=clock()-zero,moves=moves,**self.summary(),**stats())
            # Colab runner reports peak RSS via common.log.
            if (ROOT/'halt').exists():return
        self.refit(12)
        self.checkpoint(name+'final')
        log('grid_final',tag=name,elapsed=clock()-zero,**self.summary(),**stats())
def load(tag):
    with np.load(ROOT/'runs'/f'{tag}.npz') as z:
        if 'theta' in z:
            assert not z['active'].any()
            return np.rint(z['theta']/STEP)%128,z['w'],z['edges']
        return z['q'],z['w'],z['edges']
if __name__=='__main__':
    start()
    try:
        job=Grid(Problem(),*load(sys.argv[1]))
        job.descent(sys.argv[2],int(sys.argv[3]))
        del job
    finally:finish()



