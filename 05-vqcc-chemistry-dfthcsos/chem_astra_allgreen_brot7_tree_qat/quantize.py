# SPDX-License-Identifier: Apache-2.0
"""Freeze rounded high-sensitivity angles, refit all unfrozen angles and weights."""
from shrink import *
from qat import Angles,encode,words,from_words
from dual import pack
from rank import canonical,ranks
import scipy,platform
from hashlib import sha256
class Freeze(Angles):
    def lock(self,x,frac):
        a,w=self.split(x)
        u,mass,_,_=self.forward_angles(a)
        z,y=self.forward(u,w)
        r,b,c=self.r,self.b,self.c
        gram=(y@y.T).reshape(r,c,r,c).diagonal(dim1=0,dim2=2).permute(2,0,1)
        stiff=(w@gram*w).sum(-1,True).clamp(min=1.e-13).sqrt()*mass.abs()
        v=a/self.step
        delta=(v-v.round()).abs()
        priority=stiff*(1.015-2*delta).pow(1.2)
        score=t.where(self.mask==0,1.e8,priority)
        ids=t.topk(score.flatten(),round(frac*a.numel()),sorted=False).indices
        self.mask.view(-1)[ids]=0
        a.copy_(t.where(self.mask==0,v.round()*self.step,a))
def run(src,b,name,mode='std',kappa=6.6e-6):
    t.manual_seed(6841)
    t.use_deterministic_algorithms(True)
    z=np.load('reference.npz')
    M=z['v']
    D=pack(np.load('density.npy'))
    D=D/np.linalg.norm(D)
    U,W=loadvw(src)
    target=M+.00187*np.outer(D,D)
    F=Freeze(target,W.shape,b)
    F.reg=priced(np.zeros_like(W),0.,kappa)
    x=asvec(gpu(encode(U)),gpu(W))
    a,w=F.split(x)
    check=(gpu(U)-F.forward_angles(a)[0]).abs().max()
    print('QAT',src,b,name,W.shape,'encoding',float(check),'gpu',t.cuda.get_device_name(),flush=True)
    assert float(check)<2.e-6
    if mode=='fine':
        seq=np.r_[np.geomspace(.00025,.012,21),np.linspace(.014,.050,15),np.linspace(.055,.20,21),np.linspace(.21,.60,22),np.linspace(.625,1,16)]
        steps=280
    elif mode=='short':
        seq=np.r_[.002,.005,.01,.02,.035,.05,.07,.095,.13,.17,.22,.28,.35,.42,.50,.60,.70,.80,.9,1.]
        steps=105
    else:
        seq=np.r_[np.geomspace(.0006,.02,11),np.linspace(.025,.1,10),np.linspace(.115,.30,10),np.linspace(.325,.6,9),np.linspace(.65,1,8)]
        steps=155
    start=time.monotonic()
    x=train(F,x,steps=500,hist=10,update=125,report=500,eps=.001)
    for k,j in enumerate(seq):
        F.lock(x,j)
        count=steps if k!=len(seq)-1 else 1200
        print('freeze',k+1,'of',len(seq),round(j,5),flush=True)
        x=train(F,x,steps=count,hist=10,update=min(count,300),eps=.00068,report=count)
        a,w=F.split(x)
        if (k+1)%10==0 or k==len(seq)-1:
            val=float(F.value_grad(x)[2].sqrt())
            print('checkpoint',round(j,5),val,time.monotonic()-start,flush=True)
    W=cpu(w).astype(float)
    q=words(cpu(a).astype(float),b)
    U=from_words(q,b)
    e,pen=calc(U,W,M)
    np.savez(name+'.npz',angle_words=q,w=W,bits=b,progress=1.)
    info=dict(src=src,brot=b,name=name,mode=mode,shape=W.shape,price=kappa,raw_error_2=e,mixed_price_Ha=pen,
              cuda=t.version.cuda,gpu=t.cuda.get_device_name(),torch=t.__version__,python=platform.python_version(),
              scipy=scipy.__version__,numpy=np.__version__,sha256=sha256(Path(name+'.npz').read_bytes()).hexdigest())
    Path(name+'.json').write_text(json.dumps(info,indent=2))
    print('GRID',info,flush=True)
    return e
if __name__=='__main__':
    for job in sys.argv[1:]:
        src,b,name,mode=job.split(':')
        run(src,int(b),name,mode)
