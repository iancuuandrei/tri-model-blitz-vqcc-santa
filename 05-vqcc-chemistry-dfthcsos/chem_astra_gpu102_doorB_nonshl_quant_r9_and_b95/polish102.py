# SPDX-License-Identifier: Apache-2.0
"""Gauss-Seidel sweeps on all integer words. Low-rank FP64 certification before each mutation."""
from device92 import *
from apex import dm,STEP,I,J,SC,D,json
from refit102 import audit_refit,residual
def decode(q,e):
    return apex.unit(dm.reconstruct_u_vectors(q.astype(np.float64)/64,e))
class Sweep:
    def __init__(self,raw,native,e,r,b):
        self.raw=raw
        self.native=native
        self.e=e
        self.r,self.b=r,b
        self.M=gpu(raw.M)
        self.ed=gpu(e,t.int32)
        occ=np.zeros(N,int)
        levels=[]
        for a,l in e:
            levels.append(occ[a]);occ[a]=occ[l]=occ[a]+1
        self.depth=int(max(levels)+1)
        self.levels=gpu(levels,t.int32)
        self.i,self.j,self.sc=gpu(I,t.long),gpu(J,t.long),gpu(SC)
        self.base=gpu(np.arange(r),t.long)
        self.delta=gpu(np.vstack([d*np.eye(75) for d in (-1,1,-2,2)]))
        self.ia,self.ib=gpu(np.array(np.triu_indices(16,1)),t.long)
        self.keep=6
    def chart(self,words):
        a=words.reshape(-1,75)*STEP
        rows=len(a)
        u=t.empty((rows,N),device='cuda',dtype=t.float64)
        self.native("chart",(rows,1),(96,1),a,self.ed,self.levels,u,*[t.empty_like(a) for _ in range(3)],self.depth)
        return t.nn.functional.normalize(u,dim=1)
    def proj(self,u):
        return u.index_select(1,self.i).mul_(u.index_select(1,self.j)).mul_(self.sc)
    def rough(self,q,p,a,beta,E32,ea):
        r=self.r
        v=self.chart(q)
        z=self.proj(v).view(r,-1,D).sub_(p[:,None,:]).float()
        ez=(z.view(-1,D)@E32).view_as(z)
        zz=z.square().sum(-1)
        za=(a[:,None,:]*z).sum(-1)
        delta=4*(z*ea[:,None,:]).sum(-1)+2*beta*(z*ez).sum(-1)
        delta+=2*a.square().sum(-1,keepdim=True)*zz+2*za.square()+4*beta*za*zz+beta.square()*zz.square()
        return delta.masked_fill_(zz<1.e-23,float('inf'))
    def step(self,q0,w0):
        r,b=self.r,self.b
        Q=gpu(q0)
        U=self.chart(Q)
        P=self.proj(U).reshape(r,b,D)
        W=gpu(w0)
        Y=W.mT@P
        mat=Y.reshape(-1,D)
        E=t.addmm(self.M,mat.T,mat,beta=-1.)
        before=float(E.square().sum())*1e6
        # One row from each independent W block per microbatch, with the largest pull first.
        A=W@Y
        impact=(A.reshape(-1,D)@E).view_as(A).square().sum(-1)
        order=(impact*A.square().sum(-1).sqrt()).argsort(dim=1,descending=True).T.contiguous()
        del A,impact
        accepted=[]
        k=self.keep
        for j in range(b):
            sel=order[j]
            flat=self.base*b+sel
            cur=Q[flat]
            p=P[self.base,sel]
            wr=W[self.base,sel]
            a=(wr[:,None,:]@Y).squeeze(1)
            beta=wr.square().sum(1,keepdim=True)
            ea=a@E
            E32=E.float()
            args=(p,a.float(),beta.float(),E32,ea.float())
            # All four displacements for each of the 75 angles. Pair the best direction
            # of each of the 16 most promising distinct angles (120 joint trials).
            s=(cur[:,None,:]+self.delta[None])%128
            ds=self.rough(s,*args)
            vals,dirs=ds.reshape(r,4,75).min(1)
            ids=vals.topk(16,largest=False).indices
            ind=ids+dirs.gather(1,ids)*75
            pair=(cur[:,None,:]+self.delta[ind[:,self.ia]]+self.delta[ind[:,self.ib]])%128
            dpair=self.rough(pair,*args)
            # Retain exact candidates from both families. No acceptance on an approximate score.
            choice=t.cat((ds.topk(k//2,largest=False).indices,300+dpair.topk(k//2,largest=False).indices),1)
            nq=t.cat((s,pair),1)[self.base[:,None],choice]
            z=self.proj(self.chart(nq)).view(r,k,D)-p[:,None,:]
            v=a[:,None,:]+.5*beta[:,:,None]*z
            Z=z.reshape(-1,D);V=v.reshape(-1,D)
            zz=Z@Z.T;vv=V@V.T;vz=V@Z.T
            costs=4*((V@E)*Z).sum(1)+2*(vv.diagonal()*zz.diagonal()+vz.diagonal().square())
            cross=4*(vv*zz+vz*vz.T)
            # Within a microbatch no two proposed moves use the same W block.
            # Cross Gram terms update each pending exact cost after every accepted move.
            data=cpu(t.cat((costs[:,None],cross),1))
            delta=data[:,0].reshape(r,k).copy()
            taken=[]
            for row in np.argsort(delta.min(1)):
                idx=int(np.argmin(delta[row]));cost=delta[row,idx]
                if cost < -2.e-18:
                    ix=int(row)*k+idx
                    taken.append(ix)
                    accepted.append((j,int(row),idx,float(cost*1e6)))
                    delta+=data[ix,1:].reshape(r,k)
            if taken:
                use=gpu(taken,t.long)
                vr,zr=V[use],Z[use]
                E.addmm_(vr.T,zr);E.addmm_(zr.T,vr)
                block=use//k
                row=sel[block]
                P[block,row]+=zr
                Q[flat[block]]=nq.reshape(-1,75)[use]
                Y[block]+=wr[block,:,None]*zr[:,None,:]
            del args,E32
        after=float(E.square().sum())*1e6
        q=cpu(Q).astype('u1')
        u=decode(q,self.e)
        err=float(t.linalg.vector_norm(self.proj(gpu(u))-P.reshape(-1,D)))
        assert err<1.e-10
        balance=abs(before+sum(x[-1] for x in accepted)-after)
        assert after<=before+1.e-7 and balance<1e-6,(after,before,balance)
        return q,dict(before_mHa=np.sqrt(before),after_mHa=np.sqrt(after),accepted=len(accepted),
                pairs=sum(x[2]>=k//2 for x in accepted),changed=int((q0!=q).sum()),max_delta_mHa2=max((x[-1] for x in accepted),default=None),
                gain_mHa2=before-after,balance_mHa2=balance,projector_error=err,visits=r*b,screened_singles=r*b*300,screened_pairs=r*b*120,
                exact_trials=r*b*k,word_count=q.size)
def polish(log,raw,native,source,sweeps):
    pin=json.loads((HERE/'pins.json').read_text())
    assert pin['cache']==digest(CACHE)
    if source=='SHL':
        file=HERE/'inputs/shl9.npz'
        assert digest(file)==pin['inputs']['shl9.npz']['sha256']
        z=np.load(file)
        q,e,w=z['q'],z['e'],z['w']
    else:
        file=HERE/'runs'/source/'table.npz'
        assert digest(file)==json.loads(file.with_name('cpu.json').read_text())['sha256']
        z=np.load(file)
        q,e,w=z['angle_words'][N:],z['tree_edges'],z['W']
    eng=Sweep(raw,native,e,*w.shape[:2])
    ledger=[]
    initial=q.copy()
    for i in range(sweeps):
        q,move=eng.step(q,w)
        w,fit=audit_refit(decode(q,e),w,raw.M,3)
        assert abs(move['after_mHa']-fit['before_mHa'])<1.e-7
        rec=dict(iteration=i,move=move,fit=fit,from_initial=int((q!=initial).sum()))
        log('sweep',stage=True,**rec)
        ledger.append(rec)
        np.savez(log.path/'snap.npz',q=q,e=e,w=w)
        gc.collect()
        if i>=2 and move['gain_mHa2']<.002:break
    return dict(method='C',source=source,input_sha256=digest(file),sweeps=sweeps,ledger=ledger,snap_mHa=fit['after_mHa'],sha256=digest(log.path/'snap.npz'))
if __name__=='__main__':job(sys.argv[1],polish,sys.argv[2],int(sys.argv[3]))
