# SPDX-License-Identifier: Apache-2.0
"""Rate allocation, Givens chart STE and lock-dependent integer cosets."""
from hamming import allocation,allowed,check,active_strides
from cold import entry,cleanup
from whiten import Transport
from accelerate import *
from topology import greedy,as_edges,balanced,encode_on,decode_on
from angles import tree
from gate import canonical
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
import heapq
def make_tree(U,W,b,mode):
    V=U.reshape(-1,n)
    mu=np.linalg.norm(W@makeY(U,W).reshape(len(U),W.shape[-1],-1),axis=2).ravel()
    if mode=='base':
        E=tree()[0]
    elif mode=='pair':
        E=as_edges(balanced(list(range(n))))
    elif mode=='corr':
        g=(abs(V).T*mu)@abs(V)
        d=np.clip(1.-g/np.sqrt(np.outer(g.diagonal(),g.diagonal())),0,1)
        seq=list(range(n))
        for x,y,*_ in linkage(squareform(d,checks=False),method='average'):
            seq.append((seq[int(x)],seq[int(y)]))
        E=as_edges(seq[-1])
    else:
        E=as_edges(greedy(V,mu**1.8,mode,b))
    # Every pair splits a subtree. Preserve the order of multiple splits
    # of the same vertex as well as that vertex's creation.
    v=V.copy()
    amp=np.empty(n-1)
    for k in reversed(range(n-1)):
        p,q=E[k]
        v[:,p]=np.hypot(v[:,p],v[:,q])
        amp[k]=np.sqrt(np.mean(v[:,p]**2))
    prev={0:-1};nexts=[[] for _ in range(n)]
    for k,(p,q) in enumerate(E):
        nexts[prev[p]].append(k)
        prev[p]=prev[q]=k
    avail=[];order=[]
    def extend(k):
        for j in nexts[k]:heapq.heappush(avail,(-amp[j],j))
    extend(-1)
    while avail:
        _,k=heapq.heappop(avail)
        order.append(k);extend(k)
    assert len(order)==n-1
    return E[order],amp[order]
from codes import contract,assign,valid
def quantize(src,name,b,mode,scheme,depth,price):
    M,A,G,D=setup()
    # Reserve under one quarter of the adapter for this path.
    t.cuda.set_per_process_memory_fraction(.20)
    f=np.load(src+'.npz');U,W=f['V'],f['W']
    U=U/np.linalg.norm(U,axis=-1,keepdims=True)
    E,amp=make_tree(U,W,b,mode)
    counts=allocation(scheme) if scheme.startswith("h") else []
    stride,chain=contract("full" if counts else scheme,amp,b)
    step=np.pi/(1<<(b-1))
    D/=np.linalg.norm(D)
    F=Transport(M+.0021*np.outer(D,D),W.shape,E)
    F.step=gpu(stride*step)
    F.origin=t.zeros_like(F.mask)
    x=asvec(gpu(encode_on(U,E)),gpu(W))
    a,w=F.split(x)
    assert float((gpu(U)-F.forward_angles(a)[0]).abs().max())<2e-6
    if depth=='test':
        seq=np.r_[.00025,.00075,.0018,.0038,.007,.012,.018,.026,.038,.054,.072,.097,.127,.17,.22,.29,.37,.45,.54,.64,.76,.9,1.]
        initial=300;iters=106;final=720
    elif depth=='mid':
        seq=np.r_[np.geomspace(.00015,.02,16),np.linspace(.025,.10,12),np.linspace(.11,.31,12),np.linspace(.336,.62,10),np.linspace(.66,1,9)]
        initial=600;iters=154;final=960
    elif depth=='deep':
        seq=np.r_[np.geomspace(.00006,.018,39),np.linspace(.019,.08,27),np.linspace(.083,.20,21),np.linspace(.205,.5,20),np.linspace(.508,1,13)]
        initial=840;iters=210;final=1240
    else:raise ValueError(depth)
    start=time.monotonic()
    F.rate.copy_(gpu([price,5e-7,1.5e-10,1.2e-6]))
    run=solver(F,x,hist=12,eps=.00029)
    x=run(x,initial)
    a,w=F.split(x)
    mass=cpu(F.forward_angles(a)[1])
    origin=assign(cpu(a).astype(float)/step,mass,stride,chain)
    F.origin.copy_(gpu(origin*step))
    print(name,mode,scheme,depth,'amp',amp[0],amp[-1],'base',float(F.value_grad(x)[2].sqrt())*1e3,flush=True)
    log=[]
    for k,j in enumerate(seq):
        a,w=F.split(x)
        _,g,mass,mu=F.stiffness(x)
        v=(a-F.origin)/F.step
        delta=(v-v.round()).abs()
        score=mu.sqrt()*mass*(1.027-2*delta).pow(.60)*F.step
        score=t.where(F.mask==0,1e8,score)
        ids=t.topk(score.flatten(),round(j*a.numel()),sorted=False).indices
        prior=cpu(F.mask)==0 if counts else None
        F.mask.view(-1)[ids]=0
        if counts:
            raw=cpu(a).astype(float)/step
            mask=cpu(F.mask)==0
            org=allowed(raw,cpu(mass).astype(float),counts,(prior,mask))
            sc=active_strides(counts)
            adj=np.rint((raw-org)/sc)*sc+org
            a.copy_(t.where(F.mask==0,gpu(adj*step),a))
        else:a.copy_(t.where(F.mask==0,v.round()*F.step+F.origin,a))
        F.metric.copy_(2*mu*mass**2*F.mask)
        F.frac.fill_(j)
        F.ste.fill_(.012 if .002<j<.65 else 0.)
        F.penalty.fill_(.00005*(1+5*j))
        x=run(x,iters if j<1 else final)
        if k%5==0 or k==len(seq)-1:
            val=float(F.value_grad(x)[2].sqrt())
            log.append([k+1,float(j),val])
            print(name,'locked',k+1,'/',len(seq),round(j,6),val*1000,'seconds',round(time.monotonic()-start,1),flush=True)
    a,w=F.split(x)
    W=cpu(w).astype(float)
    q=np.rint(cpu(a).astype(float)/step).astype(np.int64)%(1<<b)
    valid(q,stride,chain)
    if counts:check(q,counts)
    U=decode_on(q,E,b)
    y=makeY(U,W)
    e=np.linalg.norm(y.T@y-M)
    stats=dict(src=src,name=name,bits=b,mode=mode,scheme=scheme,depth=depth,price=price,error2=e,log=log,
             shape=W.shape,amp=amp.tolist(),stride=stride.tolist(),chain=chain.tolist(),reserved=t.cuda.max_memory_reserved(),**describe(W))
    np.savez(name+'.npz',angle_words=q,w=W,bits=b,tree_edges=E,stride=stride,chain=chain,counts=counts,progress=1.)
    Path(name+'.json').write_text(json.dumps(stats,indent=2))
    print('EXACT GRID',name,e*1000,describe(W),'GPU reserved',t.cuda.max_memory_reserved(),flush=True)
def main():
    for arg in sys.argv[1:]:
        src,name,b,mode,scheme,depth,price=arg.split(':')
        quantize(src,name,int(b),mode,scheme,depth,float(price))
        cleanup()
if __name__=='__main__':entry(main)




