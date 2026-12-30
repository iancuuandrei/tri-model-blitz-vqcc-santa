# SPDX-License-Identifier: Apache-2.0
"""Exact two-row conditional trellis for omitted low ANF masks on arbitrary-length chains."""
from search import *
import itertools
def terminal_ok(q,spec):
    A=quads(len(q))
    rank=audit(q)
    for j,m in spec.items():
        d=q[:,j*5:j*5+5]^q[:,j*5-5:j*5]
        assert not np.bitwise_xor.reduce(d[A],axis=1).any(),j
        assert rank['M16'][j]<=m,(j,m)
    assert np.all((q>>6)==((q>>5)&1))
    return rank
def val(z,words):
    return z.gather(-1,words[...,None]).squeeze(-1).sum(-1)
def parity4(w):
    return w[:,0]^w[:,1]^w[:,2]^w[:,3]
def conditional(z,w,tag,look,k,goal,rounds=1):
    """For each group, hold two rows fixed. Solve the other two jointly.
    A chosen five-lane delta at row i fixes row j. The second syndrome follows
    from the XOR relation. Try all 6 fixed pairs and retain only group improvements."""
    a=t.arange(len(w),device=w.device)
    v=val(z,w)
    best=z.new_full((len(w),),float('inf'))
    if (parity4(w)==goal).all():best=v.sum(1)
    else:best=t.where((parity4(w)==goal).all(1),v.sum(1),best)
    keep=w.clone()
    domain=rngs(64)
    for rep in range(rounds):
        for i,j in itertools.combinations(range(4),2):
            other=sorted({0,1,2,3}-{i,j})
            off=goal^w[:,other[0]]^w[:,other[1]]
            joint=z[:,i]+z[:,j].gather(-1,off[...,None]^domain)
            xi,cost=solve(joint,look,k,tag[:,i])
            take=cost+v[:,other].sum(1)
            use=take<best
            keep[use]=w[use]
            keep[use,i]=xi[use]
            keep[use,j]=(off^xi)[use]
            best=t.minimum(best,take)
        w=keep.clone()
        v=val(z,w)
    assert (parity4(keep)==goal).all()
    return keep,best
class Terminal(Part):
    def __init__(self,a,b,m,seed,C):
        super().__init__(a,b,m,seed,C,True)
        self.terminal=True
    def trace(self,ix,K=24):
        if self.k==14:return super().trace(ix,K)
        n=self.n
        ids=gpu(quads(n),t.long)
        if self.pair:
            z=self.data[ix]
            delta,_=solve(z,self.look,self.k,self.T[0])
            keep,_=conditional(z[ids],delta[ids],self.T[0][ids],self.look,self.k,t.zeros_like(delta[ids[:,0]]),2)
            delta[ids]=keep
            first=self.root[ix[:,None],rngs(5),delta].long()
            words=t.cat((first,first^delta),1)
            result=val(z,delta)
        else:
            cen=self.total(ix).argmin(1)
            tags=t.stack([cen^s for s in self.T],1)
            z=self.data[ix].view(n,self.dim,5,64)
            words,_=solve(z.flatten(0,1),self.look,self.k,tags.flatten())
            words=words.view(n,self.dim,5)
            data=z[ids].transpose(1,2).flatten(0,1)
            ww=words[ids].transpose(1,2).flatten(0,1)
            tg=tags[ids].transpose(1,2).flatten(0,1)
            # The common 30-bit quartet parity is a free variable.
            # Try several anchors. Any node supplies a syndrome-compatible parity.
            best=data.new_full((len(ids),),float('inf'))
            keep=ww.clone().view(len(ids),self.dim,4,5)
            p=parity4(ww).view(len(ids),self.dim,5)
            for h in sorted({0,self.dim//2,self.dim-1}):
                goal=p[:,h:h+1].expand_as(p).reshape(-1,5)
                out,cost0=conditional(data,ww,tg,self.look,self.k,goal,1)
                c=cost0.view(len(ids),-1).sum(1)
                take=c<best
                keep[take]=out.view_as(keep)[take]
                best=t.minimum(best,c)
            words[ids]=keep.transpose(1,2)
            result=val(z,words).sum(-1)
            words=words.reshape(n,-1)
        return cpu(words|((words&32)<<1)).astype('u1'),cpu(result)
def project(q,e,w,g,h,spec,seed,steps=5400,one=.09):
    q,e,g,h=arrange(q,e,g,h,spec,seed,steps,one,1.)
    z=cost(q,g,h)*float(4e6*STEP**2)
    z[:N]*=one
    parts=[Terminal(a,b,m,seed,z) for a,b,m in groups(spec)]
    ix=match(parts,q,95,seed,rounds=4,tries=2)
    index=cpu(ix)
    out=q[index].copy()
    for c in parts:
        out[:,c.sl],v=c.trace(ix,32)
        log('project123',j=c.j,dim=c.dim,m=30-c.k,estimated_one=float(v[:N].sum()/one),estimated_two=float(v[N:].sum()))
    terminal_ok(out,spec)
    return out,e,w.reshape(-1,w.shape[-1])[index[N:]-N].reshape(w.shape),parts,index
