# SPDX-License-Identifier: Apache-2.0
from measure import *
from itertools import combinations_with_replacement
from functools import lru_cache
from grid156 import _gf2_rank
NAMES=['11_127_37','11_127_35','12_111_35']
GRIDS={20:[[0,0,0,5,5],[0,0,2,4,4],[0,1,1,4,4]],
16:[[0,0,2,6,6],[0,1,2,5,6],[0,1,3,5,5]],
14:[[0,0,4,6,6],[0,1,3,6,6],[0,2,3,5,6]],
12:[[0,0,6,6,6],[0,1,5,6,6]]}
LAY={'P7':[20]*4+[16]*3,'P9':[20]*5+[16]*4,'P11':[20]*4+[16]*4+[14]*3,
     'P11x':[20]*4+[16]*4+[12]*3,**{'B14m'+str(m):[m] for m in GRIDS},
     **{'S'+str(n):[20]*n for n in (2,3,5)}}
def dag(ed):
    last={0:-1};parent=[];kids=[[] for _ in range(75)]
    for i,(a,b) in enumerate(ed):
        assert a in last and b not in last
        prev=last[a];parent.append(prev)
        if prev>=0:kids[prev].append(i)
        last[a]=last[b]=i
    return np.array(parent),kids
def structural(ed,order):
    par,kids=dag(ed);pos=np.argsort(order)
    assert np.array_equal(order[pos],np.arange(75)) and np.all(pos[par[1:]]<pos[1:])
    dag(ed[order])
    return dict(order=order,parent=par,total_leaf_splits=sum(not z for z in kids),
                tail_leaf_splits=sum(not kids[i] for i in order[20:]),min_parent_margin=int(min(pos[1:]-pos[par[1:]])))
def interleave(ed,h,p):
    # Reverse scheduling and legal transposition descent. No global optimum claimed.
    par,kids=dag(ed);s=h.sum(0)
    weights=4.**p
    frontier={i for i in range(75) if not kids[i]};counts=np.array(list(map(len,kids)))
    rev=[]
    for j in range(74,-1,-1):
        # Prefer low-weight leaves at expensive slots and open a branch at cheap ones.
        cut=np.median(weights[max(0,j//5*5):j+1])
        i=min(frontier,key=lambda i:(s[i] if weights[j]>=cut else -s[i],i))
        rev.append(i);frontier.remove(i)
        if i:
            counts[par[i]]-=1
            if counts[par[i]]==0:frontier.add(par[i])
    initial=pack_order(ed,s,20)
    def improve(order):
        order=order.copy()
        for _ in range(120):
            pos=np.argsort(order)
            minchild=np.full(75,75)
            np.minimum.at(minchild,par[1:],pos[1:])
            rows=np.arange(75)
            gain=(weights[:,None]-weights)*(s[order,None]-s[order])
            legal=(rows[:,None]<rows)&(rows<minchild[order,None])&(rows[:,None]>pos[par[order]])
            gain[~legal]=0
            i,j=np.unravel_index(gain.argmax(),gain.shape)
            if gain[i,j]<=1e-14:break
            order[i],order[j]=order[j],order[i]
        structural(ed,order)
        return order
    return min(map(improve,[np.array(rev[::-1]),initial]),key=lambda o:s[o]@weights)
def maxleaf(u,W):
    # 38 terminal splits, the maximum because each consumes two of 76 output wires.
    r,b,n=W.shape;v=u[76:].reshape(r,b,76)
    g=(v@v.transpose(0,2,1))**2
    masses=(W*(W@(W.transpose(0,2,1)@g@W))).sum(2)
    s=(masses.ravel()@u[76:]**2); ids=np.argsort(s)
    pairs=[];nodes={}
    for i,j in ids.reshape(-1,2):
        if j==0:i,j=j,i
        pairs.append((i,j));nodes[i]=s[i]+s[j]
    top=[]
    while len(nodes)>1:
        i,j=sorted(nodes,key=nodes.get)[:2]
        if j==0:i,j=j,i
        top.append((i,j));nodes[i]+=nodes.pop(j)
    ed=np.array(top[::-1]+pairs[::-1]);assert structural(ed,np.arange(75))['tail_leaf_splits']==38
    return ed
def source(name,cont=False,alt=False):
    key=name+('_continuous' if cont else '_7bit')
    file=old/'chem'/('diag_'+key+'.npz')
    z=dict(np.load(file));ed,x,mid,h=[z[k] for k in ('ed','x','mid','h')]
    f=dict(np.load(c/name/'candidate.npz'))
    u=decode156(f['angle_words'],f['tree_edges'])
    if cont:
        rel=dict(np.load(old/'chem'/('relax_'+name+'.npz')))
        u[76:]=rel['U'].reshape(-1,76);f['W']=rel['W']
    car=(mid[:,:5]//64).astype('u1')
    if alt:
        ed=maxleaf(u,f['W'])
        x,mid=chart156(u,ed,car)
        h[76:]=schur156((x+mid)[76:],ed,f['W'])
    assert not np.any(h[:76])
    return dict(ed=ed,x=x,mid=mid,h=h,u=u,car=car,f=f,source_sha=g.sha256_file(file))
def reorder(z,order):
    ed=z['ed'][order];stats=structural(z['ed'],order)
    x=z['x'][:,order].copy();mid=z['mid'];r=np.ones_like(z['u'],dtype=int)
    for k in reversed(range(75)):
        a,b=ed[k];x[:,k]*=r[:,a]*r[:,b]
        flip=x[:,k]>=31.5
        x[:,k]-=64*flip
        r[:,a]*=(1-2*flip.astype(int))*(1-2*(mid[:,k]!=mid[:,order[k]]).astype(int))
    u=z['u'];v=decode156(x+mid,ed)
    diff=np.max(abs(v-u*np.sign((v*u).sum(1,keepdims=True))))
    assert diff<1e-12,diff
    # Rigorous componentwise bound for every entry of each normalized row projector.
    bound=2*diff*max(np.max(abs(v)),np.max(abs(u)))
    assert bound<1e-12
    stats.update(aligned_vector_max=diff,projector_max_bound=bound,ungauged_max=np.max(abs(decode156((z['x']+mid)[:,order],ed)-decode156(z['x']+mid,z['ed']))))
    return x,z['h'][:,order],stats
def schedule_p(ms,profile=0,shared=False):
    p=np.array([GRIDS[m][min(profile,len(GRIDS[m])-1)] for m in ms])
    if shared:p[:-1]=np.maximum(p[:-1],p[1:])
    return np.r_[np.zeros(75-p.size,int),p.ravel()]
def setup_cost(x,h):
    # C[k,p,h,r] for all lifts r, proving correctness by enumerating every legal signed tick.
    n=(len(x)+15)//16; C=np.empty((75,7,n,64));ticks=np.arange(-32,32)
    for i in range(0,75,5):
        e=h[:,i:i+5,None]*(x[:,i:i+5,None]-ticks)**2
        for p in range(7):
            d=1<<p;z=e.reshape(len(x),5,-1,d).min(2)
            z=np.add.reduceat(z,np.arange(0,len(x),16),axis=0).transpose(1,0,2)
            C[i:i+5,p]=z[:,:,(np.arange(64)+32)%d]
    return C
def costs(C,h,p,shared):
    s=h.sum(0);B=s.sum()/12
    fixed=(s@4.**p)/12/B
    prefix=s[p==0].sum()/12
    v=0.;a=np.arange(75);free=C[a,0,:,0].sum(1)
    if shared:
        for j in range(5):
            idx=a[(p>0)&(a%5==j)]
            if len(idx):v+=C[idx,p[idx]].sum(0).min(1).sum()
    else:
        idx=a[p>0];v=C[idx,p[idx]].min(2).sum()
    return dict(p=p.reshape(15,5),fixed=fixed,hybrid=(v+prefix)/B,actual_ratio=(v+free[p==0].sum())/B)
def dp(C,h,ms,shared,mode):
    # Exact resource DP. Shared histories are nondecreasing across distinct tiers.
    s=h.sum(0);start=15-len(ms)
    groups=([np.where(np.r_[[-1]*start,ms[1:],ms[-1]]==m)[0] for m in dict.fromkeys(ms)]
            if shared else [np.array([i]) for i in range(start,15)])
    out=np.zeros((15,5),int)
    for blocks in ([groups] if shared else [[b] for b in groups]):
        target=tuple(30-ms[min(int(b[0])-start+int(shared),len(ms)-1)] for b in blocks)
        shape=tuple(i+1 for i in target)
        hist=list(combinations_with_replacement(range(7),len(blocks)))
        k=np.full(shape,np.inf);k[(0,)*len(blocks)]=0
        paths=[]
        for lane in range(5):
            y=np.full(shape,np.inf);choice=np.full(shape,-1,int)
            # Collapse repeated widths in a tier before enumeration.
            tables=[C[b*5+lane].sum(0) for b in blocks]
            base=[s[b*5+lane].sum()/12 for b in blocks]
            for i,seq in enumerate(hist):
                if mode=='independent_lift':v=sum(C[b*5+lane,d].min(2).sum() for b,d in zip(blocks,seq))
                elif mode=='fixed':v=sum(a*(4**b) for a,b in zip(base,seq))
                else:
                    v=sum(tb[b] for tb,b in zip(tables,seq)).min(1).sum()
                    if mode=='hybrid':
                        v+=sum(a-tb[0,:,0].sum() for a,tb,b in zip(base,tables,seq) if b==0)
                fr=tuple(slice(0,n-b) for n,b in zip(shape,seq));to=tuple(slice(b,n) for n,b in zip(shape,seq))
                trial=k[fr]+v;ok=trial<y[to]
                choice[to][ok]=i;np.minimum(y[to],trial,out=y[to])
            k=y;paths.append(choice)
        t=target
        for lane in reversed(range(5)):
            i=paths[lane][t];assert i>=0
            seq=hist[i]
            for b,d in zip(blocks,seq):out[b,lane]=d
            t=tuple(u-v for u,v in zip(t,seq))
        assert not any(t)
    pred=np.array(ms[1:]+ms[-1:] if shared else ms)
    assert np.all(out[start:].sum(1)==30-pred)
    if shared:assert np.all(np.diff(out[start:],axis=0)>=0)
    return out.ravel()



