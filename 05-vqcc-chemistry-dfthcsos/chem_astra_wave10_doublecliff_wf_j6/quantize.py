# SPDX-License-Identifier: Apache-2.0
"""Signed 7-bit training in an explicit Givens chart. Every accepted table is decoded again."""
from accelerate import *
from angular import Chart
from charts import trees,encode_on,decode_on
from progressive import Scheduled
class Seven(Penalty,Scheduled):
    def __init__(self,M,shape,E):
        Chart.__init__(self,M,shape,E,0.)
        self.penalties()
        self.noise=t.zeros_like(self.mask)
        self.noise_weight=gpu(0.)
        self.frac=gpu(0.)
    def pre(self,x,eps):
        a,w=self.split(x)
        z,gram,mass,mu=self.stiffness(x)
        damp=eps*mu.mean()+.00004*w.square().sum(-1,True)
        uz=1./(2*(mu+damp)*(mass.square()+.0015**2))
        return uz,self.inverse(w,gram,eps)
    inverse=Fast.inverse
    def lock_rows(self,x,frac,policy,power):
        self.lock(x,frac,policy,power)
        self.frac.fill_(frac)
    def clean(self,x):
        return Chart.value_grad(self,x)
class Noisy(Seven):
    """Common random numbers within each line search. The noise scale is NOT the grid penalty."""
    def value_grad(self,x):
        val,g,err=self.clean(x)
        a,w=self.split(x)
        val1,g1,_=self.clean(asvec(a+self.noise,w))
        val2,g2,_=self.clean(asvec(a-self.noise,w))
        return val+.5*self.noise_weight*(val1+val2),g+.5*self.noise_weight*(g1+g2),err

def inject(target,U,W,E,name,cycles):
    F=Noisy(target,W.shape,E)
    F.rate.copy_(gpu([2.4e-5,1.8e-6,7.e-10,1.4e-6]))
    x=asvec(gpu(encode_on(U,E)),gpu(W))
    run=solver(F,x,hist=10,eps=.00025)
    rng=np.random.default_rng(74403)
    for it in range(cycles):
        F.noise.copy_(gpu(rng.uniform(-np.pi/128,np.pi/128,F.noise.shape)))
        F.noise_weight.fill_(.00055*.87**it)
        x=run(x,93)
        a,w=F.split(x)
        print(name,'paired noise',it,float(F.clean(x)[2].sqrt())*1e3,float(F.clean(asvec(a+F.noise,w))[2].sqrt())*1e3,flush=True)
    U=cpu(F.forward_angles(a)[0]).astype(float);U/=np.linalg.norm(U,axis=2,keepdims=True)
    W=cpu(w).astype(float)
    np.savez(name+'-noise.npz',V=U,W=W)
    return U,W
def run_q(U,W,M,D,E,name,mode='screen',policy='price',power=1.05,penalty=.0015,cls=Seven,price=1.1e-5):
    target=M+.00232*np.outer(D,D)
    full=mode=='full';deep=mode=='deep'
    U,W=inject(target,U,W,E,name,7 if full or deep else 3)
    gc.collect();t.cuda.empty_cache()
    F=cls(target,W.shape,E)
    x=asvec(gpu(encode_on(U,E)),gpu(W))
    a,w=F.split(x)
    check=(gpu(U)-F.forward_angles(a)[0]).abs().max()
    print('encoding',name,len(F.levels),float(check),flush=True)
    assert float(check)<2.e-6
    if full or deep:
        counts=[39,27,21,20,13] if full else [34,48,54,60,35]
        seq=np.r_[np.geomspace(.00006,.018,counts[0]),np.linspace(.019,.08,counts[1]),np.linspace(.083,.20,counts[2]),np.linspace(.205,.5,counts[3]),np.linspace(.508,1,counts[4])]
        initial=840;iters=210 if full else 175;final=1240
    else:
        seq=np.r_[.00025,.0007,.0015,.0029,.005,.008,.012,.018,.026,.038,.054,.072,.095,.125,.16,.20,.25,.31,.38,.46,.56,.67,.8,.93,1.]
        initial=320;iters=111;final=700
    start=time.monotonic()
    F.rate.copy_(gpu([price,7e-7,1.5e-10,2.5e-6]))
    run=solver(F,x,hist=12,eps=.00029)
    resume=Path(name+'-resume.npz')
    first=0
    if os.getenv('LOCAL_QAT_RETRY')=='1' and resume.exists():
        with np.load(resume,allow_pickle=False) as saved:
            assert np.array_equal(saved['E'],E)
            assert np.array_equal(saved['settings'],[iters,final,power,penalty,price,len(seq)])
            x=gpu(saved['x'])
            F.mask.copy_(gpu(saved['mask']))
            first=int(saved['next'])
            print('resume from local stage',first,flush=True)
    if first==0:x=run(x,initial)
    if first==0 and penalty:
        for p0 in np.geomspace(.000012,penalty,11 if full or deep else 4):
            F.lock_rows(x,0.,policy,power)
            F.penalty.fill_(p0)
            x=run(x,iters)
    for k,j in enumerate(seq):
        if k<first:continue
        F.lock_rows(x,j,policy,power)
        F.ste.fill_(.012 if .002<j<.65 else 0.)
        F.penalty.fill_(penalty*(1+5*j))
        x=run(x,iters if j<1 else final)
        if (k+1)%8==0 and j<1:
            tmp=resume.with_suffix('.tmp.npz')
            np.savez(tmp,x=cpu(x),mask=cpu(F.mask),next=k+1,E=E,settings=[iters,final,power,penalty,price,len(seq)])
            tmp.replace(resume)
        if k%(10 if full or deep else 4)==0 or k==len(seq)-1:
            val=float(F.value_grad(x)[2].sqrt())
            print(name,'locked',k+1,'/',len(seq),round(j,6),val*1000,'seconds',round(time.monotonic()-start,1),flush=True)
    a,w=F.split(x)
    W=cpu(w).astype(float)
    q=np.rint(cpu(a).astype(float)*(64/np.pi)).astype(np.int64)%128
    U=decode_on(q,E)
    y=makeY(U,W)
    e=np.linalg.norm(y.T@y-M)
    np.savez(name+'.npz',angle_words=q,w=W,bits=7,tree_edges=E,progress=1.)
    print('EXACT GRID',name,e*1000,describe(W),'GPU reserved',t.cuda.max_memory_reserved(),flush=True)
    return e
def quantize(src,config,cls=Seven):
    M,A,G,D=setup()
    f=np.load(src+'.npz');U,W,O=f['V'],f['W'],f['O']
    fn=Path(src+'-trees.json')
    if fn.exists():
        rec=json.loads(fn.read_text());chosen,meta=rec['choice'],rec['records']
    else:chosen,meta=trees(U,W,O,A,M,src)
    D/=np.linalg.norm(D)
    for tname,name,mode,policy,power,penalty in config:
        E=np.array(meta[chosen if tname=='best' else tname]['edges'])
        run_q(U,W,M,D,E,name,mode,policy,power,penalty,cls)
        gc.collect();t.cuda.empty_cache()
if __name__=='__main__':
    args=[]
    for job in sys.argv[2:]:
        tr,out,mode,order,power,reg=job.split(':')
        args.append((tr,out,mode,order,float(power),float(reg)))
    quantize(sys.argv[1],args)
