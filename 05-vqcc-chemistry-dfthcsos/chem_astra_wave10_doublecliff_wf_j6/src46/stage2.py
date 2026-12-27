# SPDX-License-Identifier: Apache-2.0
"""A new 405-copy fit, then a soft water-filling chart and a seven-bit STE."""
from cone9 import *
from water import quantize, make_tree, Transport, encode_on,decode_on
from accelerate import solver,describe
import json,time,os
def shrink45():
    t.manual_seed(6841);t.use_deterministic_algorithms(True)
    M=np.load('reference.npz')['v']
    u,w=loadvw('p129long')
    u,w=cone_step(M,u,w,6400,'b7small',127,45)
    cleanup()
    u,w=cone_step(M,u,w,9600,'b7seed')
    assert w.shape==(9,127,45)
class Sensitivity(Transport):
    """Price the leading angular variance using actual copy projections.
    Angular speed is weighted by the radius of the split. The sum of
    squared radii equals the leaf-depth expectation of a mode vector.
    """
    def __init__(self,M,shape,E,b):
        super().__init__(M,shape,E)
        height=np.zeros(n)
        for p,q in E:
            height[p]+=1; height[q]=height[p]
        self.depth=gpu(height)
        self.strength=gpu(0.)
        self.step=np.pi/(1<<(b-1))
    def regularizer(self,u,w,z,y):
        val,du,dw=super().regularizer(u,w,z,y)
        Y=y.view(self.r,self.c,-1)
        P=w@Y
        m2=self.depth*u.square()
        s=m2.sum(-1,True)
        factor=self.strength*self.step**2/12.
        dP=(2*factor*s)*P
        dY=w.mT@dP
        dz=w@dY
        J=t.index_select(dz/self.fac,-1,self.ix).reshape(-1,n,n)
        mag=P.square().sum(-1,True)
        g=2*(J@u.reshape(-1,n,1)).reshape_as(u)+2*factor*mag*self.depth*u
        return val+factor*(s*mag).sum(),du+g,dw+dP@Y.mT+z@dY.mT

def chart(src,name,b,mode,depth,price):
    t.manual_seed(8731);t.use_deterministic_algorithms(True)
    t.cuda.set_per_process_memory_fraction(.205)
    U,W=loadvw(src)
    M=np.load('reference.npz')['v']
    D=pack(np.load('density.npy'));D/=np.linalg.norm(D)
    E,rms=make_tree(U,W,b,mode)
    step=np.pi/(1<<(b-1))
    F=Sensitivity(M+.0021*np.outer(D,D),W.shape,E,b)
    F.rate.copy_(gpu([price,3.8e-7,1.e-10,1.e-6]))
    x=asvec(gpu(encode_on(U,E)),gpu(W))
    # First adapt all projectors and signed W to a risk-weighted target.
    fast=depth=='test'
    run=solver(F,x,hist=13,eps=.00018)
    start=time.monotonic();log=[]
    for weight in [.0018,.00065,.00018,0.]:
        F.strength.fill_(weight)
        x=run(x,190 if fast else 530)
        print(name,'risk',weight,1e3*float(F.value_grad(x)[2].sqrt()),flush=True)
    # WF-b7 is soft. Penalize the coarser quantizer at each edge, keeping
    # every fine-grid decision available when moving to the final chart.
    levels=np.clip(np.rint(b+1.+np.log2(rms)),5,b).astype(int)
    coarse=1<<(b-levels)
    print(name,'levels',levels.tolist(),flush=True)
    F.step=gpu(coarse*step)
    # Set the variance factor to zero so the chart can use tensor steps.
    F.reg=super(Sensitivity,F).regularizer
    coarse_run=solver(F,x,hist=11,eps=.00023)
    for kappa in [.000018,.00006,.00012]:
        _,_,mass,mu=F.stiffness(x)
        F.metric.copy_(2*mu*mass**2)
        F.penalty.fill_(kappa)
        F.ste.fill_(.004)
        x=coarse_run(x,90 if fast else 200)
    del run,coarse_run
    cleanup()
    F.step=step
    F.ste.fill_(0.)
    run=solver(F,x,hist=13,eps=.00023)
    if fast:
        seq=np.r_[.00025,.00075,.0018,.0038,.007,.012,.018,.026,.038,.054,.072,.097,.127,.17,.22,.29,.37,.45,.54,.64,.76,.9,1.]
    else:
        seq=np.r_[np.geomspace(.00006,.014,26),np.linspace(.016,.08,17),np.linspace(.084,.20,16),np.linspace(.21,.49,15),np.linspace(.51,1.,11)]
    for k,j in enumerate(seq):
        a,w=F.split(x)
        _,g,mass,mu=F.stiffness(x)
        v=a/step
        delta=(v-v.round()).abs()
        score=mu.sqrt()*mass*(1.025-2*delta).pow(.53)
        score=t.where(F.mask==0,1e8,score)
        ids=t.topk(score.flatten(),round(j*a.numel()),sorted=False).indices
        F.mask.view(-1)[ids]=0
        a.copy_(t.where(F.mask==0,v.round()*step,a))
        F.metric.copy_(2*mu*mass**2*F.mask)
        F.frac.fill_(j)
        F.ste.fill_(.009 if .001<j<.65 else 0.)
        F.penalty.fill_(.000037*(1+6*j))
        x=run(x,(112 if fast else 183) if j<1 else 1200)
        if k%5==0 or k==len(seq)-1:
            val=float(F.value_grad(x)[2].sqrt())
            log.append([k+1,float(j),val])
            print(name,'locked',k+1,'/',len(seq),round(j,6),val*1000,'seconds',round(time.monotonic()-start,1),flush=True)
    a,w=F.split(x)
    from ste import hard_phase
    x,hard=hard_phase(F,x,step)
    print("full STE",hard,flush=True)
    a,w=F.split(x)
    W=cpu(w).astype(float)
    q=np.rint(cpu(a).astype(float)/step).astype(np.int64)%(1<<b)
    U=decode_on(q,E,b)
    y=makeY(U,W)
    e=np.linalg.norm(y.T@y-M)
    stats=dict(src=src,hard_ste=hard,name=name,bits=b,mode=mode,depth=depth,price=price,error2=e,log=log,
             shape=W.shape,amp=rms.tolist(),levels=levels.tolist(),reserved=t.cuda.max_memory_reserved(),**describe(W))
    np.savez(name+'.npz',angle_words=q,w=W,bits=b,tree_edges=E,stride=np.ones(75,np.int64),chain=np.full(75,-1,np.int64),progress=1.)
    Path(name+'.json').write_text(json.dumps(stats,indent=2))
    print('EXACT GRID',name,e*1000,describe(W),'GPU reserved',t.cuda.max_memory_reserved(),flush=True)
def main():
    for job in sys.argv[1:]:
        # research.py checks the three Stage 1 receipts before seven-bit work.
        if job=='continuous':shrink45()
        else:
            src,name,b,mode,depth,price=job.split(':')
            chart(src,name,int(b),mode,depth,float(price))
        cleanup()
if __name__=='__main__':entry(main)

