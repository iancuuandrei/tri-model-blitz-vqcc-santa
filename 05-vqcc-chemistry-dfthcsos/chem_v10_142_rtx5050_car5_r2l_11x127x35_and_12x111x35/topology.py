# Modified #135 to include the physical tree in select().
# Modified for #113 portable execution. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Search over rooted binary split trees using exactly eliminated group weights."""
from lm_engine import *
from shared_residue import validate
from schur_fast import schur_torch
STEP=np.pi/64
WAVE1=ROOT/'checkpoints'
def load_wave(shape):
    file=WAVE1/('15_95_29.npz' if shape==15 else '24_63_24.npz')
    if shape not in (15,24):raise ValueError('legacy lock requires 15 or 24')
    with np.load(file) as z:
        return z['U'],z['W'],z['H2_I']
def angles(u,edges):
    v=u.copy()
    th=np.empty((*v.shape[:-1],75))
    for k in reversed(range(75)):
        a,b=edges[k]
        th[...,k]=np.arctan2(v[...,b],v[...,a])
        v[...,a]=np.hypot(v[...,a],v[...,b])
    return th
def tree(edges):
    nodes=[1<<k for k in range(N)]
    for p,c in validate(edges)[::-1]:nodes[p]=(nodes[p],nodes[c])
    return nodes[0]
def leaves(node):
    if isinstance(node,int):return node
    return leaves(node[0])|leaves(node[1])
def edges(node):
    out=[]
    def visit(t,d):
        if isinstance(t,int):return t.bit_length()-1
        a,b=sorted(visit(z,d+1) for z in t)
        out.append((d,a,b))
        return a
    assert visit(node,0)==0
    return validate(np.array(sorted(out))[:,1:].copy())
def cluster(u,w):
    h=(u@tr(u))**2
    g=np.sum(w*(w@(tr(w)@h@w)),-1).ravel()
    profiles=normalized((u.reshape(-1,N)**2*np.sqrt(g[:,None])).T)
    sim=profiles@profiles.T
    def split(ids):
        if len(ids)==1:return 1<<int(ids[0])
        x=sim[np.ix_(ids,ids)]
        order=ids[np.linalg.eigh(np.diag(x.sum(1))-x)[1][:,1].argsort()]
        h=len(ids)//2
        return split(order[:h]),split(order[h:])
    return split(np.arange(N))
def basis(u,ed):
    # Every active split has two disjoint supports. Derivative = signed
    # subtree rescaling. At a zero child use the levelized recurrence instead.
    a=t.eye(N,device=u.device,dtype=u.dtype).expand(len(u),N,N).clone()
    sn,cs=u.sin(),u.cos()
    deriv=t.empty((len(u),75,N),device=u.device,dtype=u.dtype)
    for k in range(74,-1,-1):
        p,c=ed[k]
        aa,bb=a[:,p],a[:,c]
        deriv[:,k]=cs[:,k,None]*bb-sn[:,k,None]*aa
        a[:,p]=cs[:,k,None]*aa+sn[:,k,None]*bb
    return deriv
def stiffness(th,w,ed,u,amp):
    J=basis(th,ed)*amp[:,:,None]
    return schur_torch(u.view(*w.shape[:2],N),w,J.view(*w.shape[:2],75,N),block=12).reshape(-1,75).clamp_min_(0)
class Price:
    def __init__(self,u,w,o,chem):
        H=chem.base-full(o.ravel()@tensor(u,w))
        val,V=np.linalg.eigh(H)
        self.v=gpu(V.T)
        self.ev2=gpu(val**2)
        U,W=gpu(u),gpu(w)
        K=U@U.mT
        G=K.square()
        # D_i = I - 2 U' diag(K_i) G^-1 diag(K_i) U on the tangent plane.
        self.y=U.view(-1,N)
        self.g=4*(W*(W@(W.mT@G@W))).sum(-1).flatten()
        inv=gpu(np.linalg.inv(cpu(G)))
        B=(K[:,:,:,None]*U[:,None,:,:])
        self.elim=2*(B.mT@(inv[:,None]@B)).flatten(0,1)
        self.cost={}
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
            # Discount expensive directions which are locked first, while
            # most of the other directions are still free to relax.
            p=(s/(1+(s/3e-7)**.56)*(.88+.12*rnd)).sum(0)
            direct=(s*rnd).sum(0)
            v=self.v.square()@masks.T
            h=v[:,::2]+v[:,1::2]
            a1=t.atan2(v[:,1::2].sqrt(),v[:,::2].sqrt())/STEP
            one=((h*self.ev2[:,None])*(.65+.35*12*(a1-a1.round()).square())).sum(0)
            for k,v in zip(batch,cpu(t.stack((p,one,direct),1))): self.cost[k]=v
    def improve(self,roots):
        def key(x):return tuple(sorted([leaves(a) for a in x]))
        def allkeys(x,keys):
            if isinstance(x,tuple):
                keys.add(key(x))
                for i in x:allkeys(i,keys)
        def price(x):
            if isinstance(x,int):return np.zeros(3)
            return self.cost[key(x)]+price(x[0])+price(x[1])
        def options(x):
            a,b=x
            yield x
            for i,j in [(a,b),(b,a)]:
                if isinstance(i,tuple):
                    l,r=i
                    yield ((l,j),r)
                    yield ((r,j),l)
            if isinstance(a,tuple) and isinstance(b,tuple):
                yield ((a[0],b[0]),(a[1],b[1]))
                yield ((a[1],b[0]),(a[0],b[1]))
        def candidates(x,keys):
            if isinstance(x,int):return
            for z in options(x):allkeys(z,keys)
            for i in x:candidates(i,keys)
        keys=set()
        for x in roots.values():candidates(x,keys)
        self.add(keys)
        norm=price(roots['archived'])
        def rank(v):return (v/norm)@np.array([.92,.08,0.])
        def local(x):
            if isinstance(x,int):return x
            z=min(options(x),key=lambda a:rank(price(a)))
            if z!=x:return z
            return local(x[0]),local(x[1])
        report={}
        wins={}
        for tag,x in roots.items():
            report[tag]=dict(start=price(x).tolist())
            for k in range(15):
                keys=set()
                candidates(x,keys)
                self.add(keys)
                z=local(x)
                if z==x:break
                x=z
            wins[tag]=x
            report[tag].update(end=price(x).tolist(),cost=float(rank(price(x))),sweeps=k)
        best=min(wins,key=lambda z:report[z]['cost'])
        return edges(wins[best]),dict(prices=report,best=best,splits=len(self.cost))
def select(u,w,o,p,tag):
    roots={'cluster':cluster(u,w),'physical':tree(np.load(ROOT/'trees/T_phys_spectral_bal.npy'))}
    for name in ['T167_archived','T167_refined','T212_refined','T212_native']:
        path=ROOT/'trees'/(name+'.npy')
        roots[name.split('_')[-1] if name=='T167_archived' else name]=tree(np.load(path))
    price=Price(u,w,o,p.chem)
    e,stats=price.improve(roots)
    th=angles(u.reshape(-1,N),e)
    assert np.max(abs(dm.reconstruct_u_vectors(th/np.pi,e)-u.reshape(-1,N)))<2e-12
    log('topology',tag=tag,**stats)
    save('runs/'+tag+'.tree.json',dict(edges=e.tolist(),**stats))
    return e

