# SPDX-License-Identifier: Apache-2.0
"""Exact rank-two single and paired edits, interleaved with compressed weight fits."""
from solve import *
from cold import entry,cleanup
from dual import pack
import gc
from itertools import combinations
F64=t.float64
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
        self.i=gpu(i,t.long);self.j=gpu(j,t.long)
        self.a=self.i*n+self.j
        self.fac=gpu(fac,F64)
        ids=np.zeros((n,n),np.int64)
        ids[i,j]=ids[j,i]=np.arange(len(i))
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
    def candidates(self,U,A,EA,l,top):
        q=self.q
        co=(q*(self.unit)).cos();si=(q*(self.unit)).sin()
        klen=n-1
        height=t.zeros_like(q)
        active=t.zeros_like(U);active[:,0]=1.
        for k,(p,r) in enumerate(self.E):
            height[:,k]=active[:,p]
            active[:,r]=active[:,p]*si[:,k]
            active[:,p].mul_(co[:,k])
        # Each infinitesimal tangent and the radial term are orthogonal,
        # with the same norm, namely the incoming mass.
        d=U.new_empty((self.m,n-1,n))
        radial=t.empty_like(d)
        V=t.eye(n,dtype=F64,device=device).expand(self.m,n,n).contiguous()
        for k in reversed(range(n-1)):
            p,r=self.E[k]
            x,y=V[:,p],V[:,r]
            d[:,k]=height[:,k,None]*(co[:,k,None]*y-si[:,k,None]*x)
            x.copy_(co[:,k,None]*x+si[:,k,None]*y)
            radial[:,k]=height[:,k,None]*x
        del V
        # First-pass ordering uses the exact response except for the small
        # residual curvature term. All retained proposals receive the full term.
        H=self.unpack(A)
        G=self.unpack(EA)
        xU=U[:,None,:]
        hU=2*xU@H;gU=2*xU@G
        approx=[]
        aa=dot(A,A).view(-1,1);l=l[:,None]
        for j0 in (-2,-1,1,2):
            angle=j0*self.unit
            du=np.sin(angle)*d+(np.cos(angle)-1.)*radial
            dp2=dot(du,du);dp2=2*dp2-.5*dp2**2
            ap=dot(du,du@H+hU)
            gp=dot(du,du@G+gU)
            val=4*gp+2*aa*dp2+2*ap**2+4*l*ap*dp2+l**2*dp2**2
            approx.append(t.where(dp2>1.e-19,val,t.inf))
        pred,which=t.stack(approx,dim=-1).min(-1)
        idx=t.topk(pred,top,largest=False,sorted=True).indices
        inc=gpu([-2.,-1.,1.,2.],F64)[t.gather(which,1,idx)]
        edits=t.zeros((len(q),top,n-1),device=device,dtype=F64)
        edits.scatter_(2,idx[...,None],inc[...,None])
        pairs=list(combinations(range(top),2))
        if pairs:
            aug=t.stack([edits[:,i0]+edits[:,j0] for i0,j0 in pairs],dim=1)
            edits=t.cat((edits,aug),dim=1)
        return (q[:,None,:]+edits)%self.mod
    def sweep(self,top=4):
        U,Z,Y,E=self.residual()
        A=(self.w@Y).flatten(0,1)
        EA=A@E
        l=dot(self.w,self.w).ravel()
        q=self.candidates(U,A,EA,l,top)
        props=self.decode(q)
        z=Z.flatten(0,1)
        best=[]
        # For a single row b, write d=P(new)-P(old), a=sum_c w_bc Y_c.
        # E changes by a d^T + d a^T + ||w_b||^2 d d^T.
        for lo in range(0,self.m,96):
            s=slice(lo,lo+96)
            d=self.projectors(props[s])-z[s,None]
            h=A[s,None]+.5*l[s,None,None]*d
            cost=4*dot(d@E,h)+2*(dot(d,d)*dot(h,h)+dot(d,h)**2)
            best.append(cost.min(-1))
        cost=t.cat([v.values for v in best])
        mid=t.cat([v.indices for v in best])
        keep=t.nonzero(cost< -1.e-16).flatten()
        keep=keep[t.argsort(cost[keep])]
        count=len(keep)
        if not count:return 0,0,float(E.norm()),0
        # Include every interaction with earlier changes, also within a group.
        # A triangular Gram update permits evaluating all serial prefix costs at once.
        before=float(E.norm())
        w=self.w.flatten(0,1)
        for turn in range(24):
            opt=mid[keep]
            D=self.projectors(props[keep,opt])-z[keep]
            L=w[keep]@w[keep].T
            group=keep//self.b
            L*=group[:,None]==group[None,:]
            B=A[keep]+(t.tril(L,-1)+.5*t.diag(L.diagonal()))@D
            DB=D@B.T
            g=4*dot(D@E,B)+2*(dot(D,D)*dot(B,B)+DB.diagonal()**2)
            g+=4*t.tril(DB*DB.T+(D@D.T)*(B@B.T),-1).sum(-1)
            ok=g< -1.e-17
            if bool(ok.all()):break
            if turn==22:
                keep=keep[:int((~ok).long().argmax())]
            else:keep=keep[ok]
            if not len(keep):return 0,0,before,count
        assert bool(ok.all())
        self.q[keep]=q[keep,opt]
        num_pairs=int((opt>=top).sum())
        after=float(self.residual()[3].norm())
        predicted=before**2+float(g.sum())
        assert abs(predicted-after**2)<2e-12 and after<before,(predicted,before,after)
        return len(keep),num_pairs,after,count
class Compressed:
    # Freeze projectors and work entirely in their Gram space.
    def __init__(self,table,price=6.6e-6):
        u,z,y,e=table.residual()
        self.r,self.b,self.c=table.r,table.b,table.c
        b=self.b;r=self.r
        allz=z.flatten(0,1)
        self.G=(allz@allz.T).reshape(r,b,r,b).permute(0,2,1,3).contiguous().float()
        self.A=((z@e)@z.mT).float()
        self.K=(table.w@table.w.mT).float()
        self.start=e.square().sum().float()
        self.p=price
    def pre(self,x,eps):
        w=x.view(self.r,self.b,self.c)
        S=self.G.diagonal(dim1=0,dim2=1).permute(2,0,1)
        h=w.mT@S@w
        p=t.linalg.inv_ex(S+(.007+eps)*t.eye(self.b,device=device))[0]
        q=t.linalg.inv_ex(h+eps*t.eye(self.c,device=device))[0]
        return p,q
    def h0(self,g,pre):
        p,q=pre
        return (p@g.view(self.r,self.b,self.c)@q).flatten()
    def value_grad(self,x):
        w=x.view(self.r,self.b,self.c)
        delta=w@w.mT-self.K
        response=(self.G@delta[None]@self.G.mT).sum(1)
        err2=self.start+((response+2*self.A)*delta).sum()
        grad=(response+self.A)@w
        wa=(w.square()+2.e-13).sqrt()
        s=w.sum(1,True)
        a=wa.sum(1,True)
        sa=(s.square()+1.e-13).sqrt()
        term=a+.465*sa
        val=self.p/16*(term.square()-1.465**2*sa.square()).sum()
        add=self.p/8*(term*w/wa+(.465*term-1.465**2*sa)*s/sa)
        return .25*err2+val,(grad+add).flatten(),err2

def optimize(name,out,rounds,price):
    from finish import finish
    data=np.load(name+'.npz')
    E=data['tree_edges'];b=int(data['bits'])
    M=gpu(np.load('reference.npz')['v'],F64)
    D=gpu(pack(np.load('density.npy')),F64);D/=D.norm()
    # Candidate moves are tested on the exact packed two-body target.
    # Every round is also scored after solving for the assigned
    # one-body words and projecting the exact normalization gap.
    table=Table(M,E,gpu(data['w'],F64),gpu(data['angle_words'],F64),b)
    print('start',name,float(table.residual()[3].norm())*1e3,flush=True)
    time0=time.monotonic();rec=[];winner=None
    for k in range(rounds):
        if k:
            m,p,e,c=table.sweep(4 if k%2 else 5)
            print('edits',k,m,'pairs',p,'proposed',c,'e2',e*1e3,flush=True)
        else:m=p=c=0
        table.M=M+.0021*t.outer(D,D)
        F=Compressed(table,price)
        x=table.w.flatten().float()
        base=float(F.value_grad(x)[0])
        fn=solver(F,x,hist=11,eps=.0005)
        x=fn(x,1550 if k==0 or k==rounds-1 else 480)
        new=float(F.value_grad(x)[0])
        if new<=base:table.w=x.view_as(table.w).double()
        table.M=M
        del F,fn
        y=table.residual()[2].flatten(0,1)
        val=float((y.T@y-M).norm())*1e3
        w=cpu(table.w)
        print('refit',out,k,'raw',val,'time',round(time.monotonic()-time0,2),'reserve',t.cuda.max_memory_reserved(),flush=True)
        tag=out+'-probe'
        np.savez(tag+'.npz',angle_words=cpu(table.q).reshape(table.r,table.b,n-1).astype(np.int64),w=w,bits=b,tree_edges=E,
                 progress=1.,stride=np.ones(n-1,np.int64),chain=np.full(n-1,-1,np.int64))
        cleanup()
        res=finish(tag,.21,rounds=20)
        objective=max(res['error_1']-.01993,0.)+max(res['error_2']-.01993,0.)+.00020*max(0.,res['lambda_eff']-46.89)
        key=(objective,res['error_2'],res['lambda_eff'])
        rec.append(dict(k=k,edits=m,pairs=p,candidates=c,unadjusted_mha=val,objective=objective,metrics=res))
        if winner is None or key<winner[0]:
            winner=key,k
            for suffix in ['.npz','-measured.npz','-measured.json']:
                Path(out+suffix).write_bytes(Path(tag+suffix).read_bytes())
        Path(out+'-history.json').write_text(json.dumps(dict(best=winner[1],steps=rec),indent=2))
    print('winner',winner,flush=True)
def main():
    t.manual_seed(6841);t.use_deterministic_algorithms(True)
    t.cuda.set_per_process_memory_fraction(.227)
    for job in sys.argv[1:]:
        src,out,count,price=job.split(':')
        optimize(src,out,int(count),float(price))
        cleanup()
if __name__=='__main__':entry(main)
