# SPDX-License-Identifier: Apache-2.0
"""Build a common ordered rotation tree and explicitly score rounding on each candidate."""
import json,time
from raw import *
from dual import makeY
from topology import discrete,encode_on,decode_on,suite,as_edges,greedy,balanced
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from evaluate import assignment
def make_trees(U,W,H):
    V=U.reshape(-1,n)
    Y=makeY(U,W).reshape(len(U),W.shape[-1],-1)
    mu=np.linalg.norm(W@Y,axis=2).ravel()
    for name,e in suite(U,W,H):
        if name in ('star','comb','one_only'):continue
        yield name,e
    for power in (1.,2.):
        x=np.abs(V)**power
        g=(x.T*mu)@x
        d=np.clip(1.-g/np.sqrt(np.outer(g.diagonal(),g.diagonal())),0,1)
        seq=list(range(n))
        for p,q,*_ in linkage(squareform(d,checks=False),method='average'):
            seq.append((seq[int(p)],seq[int(q)]))
        yield 'correlation'+str(int(power)),as_edges(seq[-1])
    for p,mode in [(1.0,'absolute'),(1.0,'relative'),(1.5,'anticor'),(1.8,'absolute')]:
        yield mode+str(int(10*p)),as_edges(greedy(V,mu**p,mode))
    # For stiff rows the near-grid splits and sensitivity matter most.
    # Limit the total depth and explicitly track common low-mass support.
    ev,Q=np.linalg.eigh(H)
    vec=np.vstack([Q.T,V])
    wt=np.r_[.09*ev**2/(ev@ev),.91*mu**1.5/np.sum(mu**1.5)]
    yield 'joint',as_edges(greedy(vec,wt,'relative'))
def trees(U,W,O,A,M,name):
    Y=makeY(U,W)
    H=A-unpack(O.ravel()@Y)
    d,Q=np.linalg.eigh(H)
    mu=np.linalg.norm(W@Y.reshape(len(U),W.shape[-1],-1),axis=2)**2
    rec={}
    for title,E in make_trees(U,W,H):
        q=discrete(U,E);u=decode_on(q,E)
        # Actual uncorrected 2-body error. Only a tree screen.
        y=makeY(u,W)
        er=np.linalg.norm(y.T@y-M)
        e1=assignment(H,decode_on(discrete(Q.T,E),E))
        mass=np.ones_like(u);mass[...,1:]=0.
        weight=np.empty_like(q,dtype=float);height=np.zeros(n,dtype=int)
        a=encode_on(U,E)
        for k,(p,r) in enumerate(E):
            weight[...,k]=mass[...,p]
            mass[...,r]=mass[...,p]*np.sin(a[...,k])
            mass[...,p]*=np.cos(a[...,k])
            height[p]+=1;height[r]=height[p]
        degree=np.bincount(E.ravel()).max()
        cost=np.sqrt(np.sum((1-(u*U).sum(-1)**2)*mu)*4)
        head=np.mean(np.abs(u)<1.e-6)
        score=.6*cost+.32*er+.08*e1+.002*max(0,height.max()-9)
        rec[title]=dict(raw_2_mha=er*1000,fixed_h1_mha=e1*1000,sensitivity=cost,score=score,zeros=head,
            height=int(height.max()),max_degree=int(degree),leaves=int((np.bincount(E.ravel())==1).sum()),edges=E.tolist())
        print('tree',title,*np.round([er*1000,e1*1000,cost*1000,head,score*1000],3),height.max(),degree,flush=True)
    choice=min(rec,key=lambda k:rec[k]['score'])
    Path(name+'-trees.json').write_text(json.dumps(dict(choice=choice,records=rec),indent=2))
    print('chosen',choice,flush=True)
    return choice,rec
if __name__=='__main__':
    f=np.load(sys.argv[1]+'.npz')
    r=np.load('reference.npz')
    trees(f['V'],f['W'],f['O'],r['a'],r['v'],sys.argv[1])
