# SPDX-License-Identifier: Apache-2.0
"""Select permutation and topology using exact per-split Schur weights.
The annealed prices interpolate direct nearest-grid cost and expected cost.
"""
from topology import *
class Profile(Price):
    def __init__(self,u,w,o,chem):
        super().__init__(u,w,o,chem)
        Y=tensor(u,w)
        a=(w@Y.reshape(len(w),w.shape[2],-1)).reshape(-1,D)
        F=((a@a.T)*(u.reshape(-1,N)@u.reshape(-1,N).T))
        # Ray-pair preconditioner discounts rays with a highly correlated
        # alternative in other sectors. It is an estimator, not a bound.
        diag=F.diagonal().copy()
        F.flat[::len(F)+1]+=.0004*np.mean(diag)+.006*diag
        resp=1/np.maximum(np.linalg.inv(F).diagonal()*diag,1.)
        self.rel=gpu(resp)
    def add(self,keys):
        missing=sorted(set(keys)-self.cost.keys())
        for i in range(0,len(missing),64):
            batch=missing[i:i+64]
            masks=gpu(np.array([[(z>>j)&1 for j in range(N)] for pair in batch for z in pair]))
            ax,bx=masks[0::2],masks[1::2]
            a,b=(self.y.square()@ax.T).clamp_min(1.e-50).sqrt(),(self.y.square()@bx.T).clamp_min(1.e-50).sqrt()
            ratio=b/a
            d=self.y[:,None,:]*(bx[None]/ratio[...,None]-ax[None]*ratio[...,None])
            s=self.g[:,None]*((a.square()+b.square())-(d*(d@self.elim)).sum(-1)).clamp_min(0)
            x=t.atan2(b,a)/STEP
            rnd=12*(x-x.round()).square()
            v=self.v.square()@masks.T
            h=v[:,::2]+v[:,1::2]
            a1=t.atan2(v[:,1::2].sqrt(),v[:,::2].sqrt())/STEP
            one=((h*self.ev2[:,None])*(.75+.25*12*(a1-a1.round()).square())).sum(0)
            def energy(a,tau,p,frac):
                return (a/(1+(a/tau)**p)*(1.-frac+frac*rnd)).sum(0)
            adj=s*self.rel[:,None]
            stats=[energy(s,3e-7,.56,.12),one,energy(s,3e-7,.56,.88),
                energy(adj,2e-6,.58,.64),energy(s,1e-5,.72,.44),energy(s,4e-7,.77,.24),
                (s*rnd).sum(0)]
            for k,v in zip(batch,cpu(t.stack(stats,1))): self.cost[k]=v
def splits(x):
    out=[]
    def visit(x):
        if isinstance(x,int):return x
        a,b=visit(x[0]),visit(x[1])
        out.append(tuple(sorted((a,b))))
        return a|b
    visit(x)
    return out
def nodes(x):
    if isinstance(x,tuple):
        yield x
        for y in x:yield from nodes(y)
def nni(x):
    a,b=x
    for i,j in [(a,b),(b,a)]:
        if isinstance(i,tuple):
            l,r=i
            yield ((l,j),r)
            yield ((r,j),l)
    if isinstance(a,tuple) and isinstance(b,tuple):
        yield ((a[0],b[0]),(a[1],b[1]))
        yield ((a[0],b[1]),(a[1],b[0]))
def propose(x):
    for node in nodes(x):
        for opt in nni(node):yield node,opt
def search(p,r,tag):
    u,w,o=load_wave(r)
    shape='a' if r==15 else 'b'
    roots=[tree(np.array(json.loads(Path(f'runs/{shape}.tree.json').read_text())['edges'])),
           tree(np.load(A/'runs/T167_archived/edges.npy')),cluster(u,w)]
    obj=Profile(u,w,o,p.chem)
    obj.add([z for x in roots for z in splits(x)])
    def raw(x):return np.sum([obj.cost[k] for k in splits(x)],0)
    baseline=raw(roots[0])
    scores=np.array([[.15,.06,.37,.31,.06,.05,0],[.04,.05,.12,.10,.26,.43,0],
                     [.10,.04,.05,.22,.11,.08,.40],[.01,.04,.05,.66,.08,.06,.10]])
    for idx,coeff in enumerate(scores):
        alpha=coeff/baseline
        def value(x):return raw(x)@alpha
        opts=[]
        for start in roots:
            x=start
            for iteration in range(32):
                proposals=list(propose(x))
                keys=[s for _,new in proposals for s in splits(new)]
                obj.add(keys)
                changes={}
                for n,y in proposals:
                    gain=value(n)-value(y)
                    if gain>changes.get(n,(0,None))[0]+1e-11:changes[n]=(gain,y)
                if not changes:break
                def best(x):
                    if isinstance(x,int):return 0.,x
                    a,b=best(x[0]),best(x[1])
                    if changes.get(x,(0,))[0]>a[0]+b[0]:return changes[x]
                    return a[0]+b[0],(a[1],b[1])
                x=best(x)[1]
            opts.append((value(x),x))
        val,x=min(opts,key=lambda z:z[0])
        name=tag+str(idx)
        normalized=(raw(x)/baseline).tolist()
        save(f'runs/{name}.tree.json',dict(edges=edges(x).tolist(),weights=coeff.tolist(),normalized=normalized))
        log('variant_tree',name=name,score=val,normalized=normalized,splits=len(obj.cost))
if __name__=='__main__':
    start()
    try:
        p=Problem()
        for arg in sys.argv[1:]:search(p,int(arg),f'tree{arg}_')
    finally:finish()
