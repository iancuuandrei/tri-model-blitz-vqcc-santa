# SPDX-License-Identifier: Apache-2.0
"""Stiffness-ordered projected solves and two-body ablation under matched schedules."""
from angular import *
from batch import solver
from topology import as_edges,balanced,comb,huffman
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
import gc

def blocks(U,W,num=16):
    V=U.reshape(-1,n)**2
    sim=V.T@(V*np.linalg.norm(W,axis=2).reshape(-1,1))
    sim=sim/np.sqrt(np.outer(np.diag(sim),np.diag(sim)))
    d=1-np.minimum(1,sim)
    L=linkage(squareform(d,checks=False),method='average')
    ix=fcluster(L,num,criterion='maxclust')
    groups=[np.where(ix==k)[0].tolist() for k in range(1,num+1)]
    groups.sort(key=lambda g:g[0])
    print('learned groups',groups,flush=True)
    return as_edges(balanced([balanced(g) for g in groups]))
class Scheduled(Chart):
    def lock(self,x,frac,policy='price',power=1.2):
        a,w=self.split(x)
        z,g,mass,mu=self.stiffness(x)
        v=a/self.step
        delta=(v-v.round()).abs()
        scale=mu.sqrt()
        if policy=='flat':scale=w.norm(dim=-1,keepdim=True)
        if policy=='reduced':
            d,V=t.linalg.eigh(g)
            scale=(((w@V)**2)*d[:,None].clamp(min=1e-8).sqrt()).sum(-1,True).sqrt()
        score=scale*mass*(1.027-2*delta).pow(power)
        score=t.where(self.mask==0,1e8,score)
        ids=t.topk(score.flatten(),round(frac*a.numel()),sorted=False).indices
        self.mask.view(-1)[ids]=0
        a.copy_(t.where(self.mask==0,v.round()*self.step,a))
        self.metric.copy_(2*mu*mass**2*self.mask)
def schedule(U,W,M,D,E,name,policy='price',power=1.2,mode='screen',penalty=0.,price=6.6e-6):
    F=Scheduled(M+.0019*np.outer(D,D),W.shape,E,price)
    x=asvec(gpu(encode_on(U,E)),gpu(W))
    a,w=F.split(x)
    check=(gpu(U)-F.forward_angles(a)[0]).abs().max()
    print('encoding',name,len(F.levels),float(check),flush=True)
    assert float(check)<2.e-6
    quick=mode=='screen'
    if quick:
        seq=np.r_[.0005,.0012,.0027,.005,.008,.012,.018,.026,.038,.054,.072,.095,.125,.16,.20,.25,.31,.38,.46,.56,.67,.8,.93,1.]
        initial=220;iters=105;final=640
    else:
        seq=np.r_[np.geomspace(.00006,.018,39),np.linspace(.02,.08,27),np.linspace(.084,.20,21),np.linspace(.21,.5,20),np.linspace(.525,1,13)]
        initial=920;iters=210;final=1800
    start=time.monotonic()
    run=solver(F,x,hist=11,eps=.00065)
    x=run(x,initial)
    if penalty:
        for p in np.geomspace(.000015,penalty,5 if quick else 15):
            F.lock(x,0.,policy,power)
            F.penalty.fill_(p)
            x=run(x,iters)
    for k,j in enumerate(seq):
        F.lock(x,j,policy,power)
        F.ste.fill_(.008 if .002<j<.65 else 0.)
        F.penalty.fill_(penalty*(1+5*j))
        x=run(x,iters if j<1 else final)
        if k%(5 if quick else 10)==0 or k==len(seq)-1:
            val=float(F.value_grad(x)[2].sqrt())
            print(name,'locked',k+1,'/',len(seq),round(j,6),val*1000,'ms/iter',round(1000*(time.monotonic()-start)/(initial+iters*(k+1)),3),flush=True)
    a,w=F.split(x)
    W=cpu(w).astype(float)
    q=np.rint(cpu(a).astype(float)*(64/np.pi)).astype(np.int64)%128
    U=decode_on(q,E)
    y=makeY_gpu(U,W)
    e=float((y.T@y-gpu(M,t.float64)).norm())
    s=np.abs(W.sum(1));pen=.25*np.sum((np.abs(W).sum(1)+.465*s)**2-(1.465*s)**2)
    np.savez(name+'.npz',angle_words=q,w=W,bits=7,tree_edges=E,progress=1.)
    print('EXACT GRID',name,e*1000,pen,'GPU reserved',t.cuda.max_memory_reserved(),flush=True)
    return e
def makeY_gpu(u,w):
    a=gpu(u,t.float64);a=norm(a)
    z=a[:,:,gpu(i,t.long)]*a[:,:,gpu(j,t.long)]*gpu(fac,t.float64)
    return (gpu(w,t.float64).mT@z).reshape(-1,len(fac))
def main():
    t.manual_seed(6841);t.use_deterministic_algorithms(True)
    M=np.load('reference.npz')['v']
    D=pack(np.load('density.npy'));D/=np.linalg.norm(D)
    meta=json.loads(Path('long45-trees.json').read_text())
    out=[]
    def execute(src,tree,name,policy='price',power=1.2,mode='screen',penalty=0.,price=6.6e-6):
        U,W=loadvw(src)
        if tree.startswith('block'):E=blocks(U,W,int(tree[5:]))
        else:E=np.array(meta['records'][tree]['edges'])
        e=schedule(U,W,M,D,E,name,policy,power,mode,penalty,price)
        out.append((e,src,tree,name,policy,power,penalty,price))
        gc.collect()
        Path('screen.json').write_text(json.dumps(sorted(out),indent=2))
    execute('long45','two_only','s45g','reduced',1.25)
    execute('long45','absolute','s45a','flat',1.2)
    execute('long45','block16','s45b','reduced',1.2)
    execute('long45','relative','s45f','price',1.05,penalty=.0015)
    execute('long45','pca','s45p','price',1.2)
    execute('long45','reference','s45r','price',1.2)
    execute('long45','anticor','s45u','reduced',1.15,penalty=.001,price=0.)
    e,src,tree,name,policy,power,penalty,price=min(x for x in out if x[-1])
    execute(src,tree,'full45',policy,power,'full',penalty,price)
    if out[-1][0]>.020:
        execute('long48',tree,'s48','reduced',1.2,penalty=.0007)
        execute('long48','block16','s48b','reduced',1.25)
        execute('long48','two_only','s48g','price',1.15)
        e,src,tree,name,policy,power,penalty,price=min(x for x in out if x[1]=='long48')
        execute(src,tree,'full48',policy,power,'full',penalty,price)
if __name__=='__main__':main()
