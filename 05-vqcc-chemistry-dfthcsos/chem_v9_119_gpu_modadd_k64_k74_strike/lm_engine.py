# Modified by #106 for direct dispatch, host limit and staged locking.
# SPDX-License-Identifier: Apache-2.0
# #119 restrict GPU admission, VRAM and matrix mapping.
"""Matrix-free coupled Gauss-Newton / LM solver for FeMoCo.
FP64 trust tests and gradients. FP32 global PCG, including all pairs of groups.
See RESULTS.md for objectives, parameterization and verification limits.
"""
from chemistry import *
import gc,subprocess
import torch as t
from kernels import Kernels
clock=time.monotonic
def gpu(x,dtype=t.float64):return t.as_tensor(x,device='cuda',dtype=dtype)
def cpu(x):return x.detach().cpu().numpy()
def unit(x):return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-15)
def tangent(u,h):return h-u*(u*h).sum(-1,True)
def stats():
    return dict(allocated=t.cuda.memory_allocated(),reserved=t.cuda.memory_reserved(),
         max_reserved=t.cuda.max_memory_reserved(),max_allocated=t.cuda.max_memory_allocated())
def flush():
    gc.collect()
    t.cuda.synchronize()
    t.cuda.empty_cache()
def start():
    assert os.environ['PYTORCH_CUDA_ALLOC_CONF']=='max_split_size_mb:128'
    free,used=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.used','--format=csv,noheader,nounits']).decode().strip().split(','))
    assert free>=5120
    pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).split()
    assert (used,pids) in [(0,[]),(246,[b'58852']),(246,[b'38360'])],(used,pids)
    k=ct.WinDLL("kernel32",use_last_error=True)
    k.CreateMutexW.restype=ct.c_void_p
    k.CreateMutexW.argtypes=[ct.c_void_p,ct.c_int,ct.c_wchar_p]
    handle=k.CreateMutexW(None,False,"Local\\FeMoCoV5ApexDevice0")
    assert handle and ct.get_last_error()!=183
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.cuda.set_per_process_memory_fraction(.29)
    assert '5050' in t.cuda.get_device_name()
    log('start',free_MiB=free,used_MiB=used,torch=t.__version__,cuda=t.version.cuda,gpu=t.cuda.get_device_name(),engine=sha(__file__))
def finish():
    flush()
    log('release',**stats())
    assert peak()<=850000000
class Problem:
    def __init__(self):
        self.chem=chem=Chemistry()
        t.empty(1,device='cuda')
        self.k=Kernels()
        self.M=gpu(np.load(SRC/'M.npy',mmap_mode='r'))
        self.d=gpu(chem.d)
        self.d2=float(chem.d@chem.d)
        self.aim2=2*(float(chem.gap)-AIM)
        self.target=t.addr(self.M,self.d,self.d,alpha=chem.tilt)
        self.i,self.j,self.scale=gpu(I,t.long),gpu(J,t.long),gpu(SCALE)
        sym=np.zeros((N,N),np.int32)
        sym[I,J]=sym[J,I]=np.arange(D)
        self.ij=gpu(I*N+J,t.int32)
        self.sym=gpu(sym,t.int32)
        self.s=gpu(1/SCALE)
        self.fixed=gpu(chem.base)
        self.checkpoint=ROOT/'checkpoints'
        self.checkpoint.mkdir(exist_ok=True)
    def project(self,u):
        return u.index_select(-1,self.i)*u.index_select(-1,self.j)*self.scale
    def error(self,u,w):
        y=(w.mT@self.project(u)).reshape(-1,D)
        return float(t.linalg.norm(t.addmm(self.M,y.T,y,beta=-1)))*1000
    def snap(self,u,w,stage,**extra):
        u=normalized(u)
        wc,o,m=self.chem.correct(u,w)
        ec=self.error(gpu(u),gpu(wc))
        data=dict(shape=list(w.shape),stage=stage,e_c_mHa=ec,**m,**extra)
        prefix=self.checkpoint/('_'.join(map(str,w.shape)))
        # Retain a separate low-error exploratory state when lambda exceeds budget.
        if m['lambda_eff']>=47:prefix=prefix.with_name(prefix.name+'_high')
        path=prefix.with_suffix('.json')
        best=not path.exists() or json.loads(path.read_text())['e_c_mHa']>ec
        if best:
            f=self.chem.fixed
            dest=prefix.with_suffix('.npz')
            tmp=prefix.with_suffix('.tmp.npz')
            np.savez(tmp,U=u,W=wc,H2_I=o,H1_I=np.float64(f['H1_I'].item()),Hsym_lower=f['Hsym_lower'].astype(float))
            tmp.replace(dest)
            np.savez(prefix.with_suffix('.fit.npz'),u=u,w=w)
            save(path,dict(**data,sha256=sha(dest),fit_sha256=sha(prefix.with_suffix('.fit.npz'))))
        log('snapshot',**data,best=best,**stats())
        return data
class LM:
    def __init__(self,prob,u,w,mu=.0001,beta=1e-5,cg=80):
        self.prob=prob
        self.r,self.b,self.c=r,b,c=w.shape
        self.n=r*c
        self.u,self.w=gpu(u),gpu(w)
        self.mu,self.beta,self.cg=mu,beta,cg
        self.accepted=self.attempts=0
        self.graph=None
        def buf(*size):return t.empty(size,device='cuda',dtype=t.float32)
        self.U,self.W,self.P=buf(r,b,N),buf(r,b,c),buf(r,b,D)
        self.Y,self.G=buf(r*c,D),buf(r*c,r*c)
        self.Hw,self.Hu=buf(r,b,c),buf(r,b,1)
        self.L=buf(r*b,c,c)
        self.Pu=buf(r*b,r*b)
        self.R,self.S,self.X=[buf(r*b*(N+c)) for _ in range(3)]
        self.dot=buf(1)
        self.eps=1.e-4
        self.gap_strength=1.
        self.dualY=buf(r*c)
        self.d=prob.d.float()
        self.y2=float(prob.d@prob.M@prob.d)+prob.aim2
        self.lam_penalty=1e-8
        self.trace=gpu(np.where(I==J,1.,0.))
        self.aux=None
        self.last={}
    def split(self,z):
        n=self.u.numel()
        return z[:n].view_as(self.u),z[n:].view_as(self.w)
    def join(self,a,b):return t.cat((a.flatten(),b.flatten()))
    def point(self,u,w):
        q=self.prob
        p=q.project(u)
        y=(w.mT@p).reshape(self.n,D)
        e=t.addmm(q.target,y.T,y,beta=-1.)
        err=t.dot(e.view(-1),e.view(-1))
        yd=y@q.d
        diff=(yd@yd-self.y2)/q.d2
        # The offset is -Yd. The dual witness I-d gives a smooth linearization
        # of ||H1'||_* around the occupied subspace. The constant drops out.
        absw=t.sqrt(w*w+self.eps**2)
        signed=w.sum(1)
        ell=absw.sum(1)
        offset=signed-yd.view_as(signed)
        absb=t.sqrt(offset.square()+self.eps**2)
        tax=.5*((ell-signed)*(ell+signed)).sum()
        lam=.25*(ell+absb).square().sum()+yd@(y@(self.trace-q.d))
        loss=.25*(err+self.gap_strength*diff**2)+self.beta*tax+self.lam_penalty*lam
        return loss,err,p,y,e,yd,diff,absw,signed,ell,offset,absb,tax
    def linearize(self):
        q=self.prob
        u,w=self.u,self.w
        loss,err,p,y,e,yd,diff,absw,signed,ell,off,ab,tax=self.point(u,w)
        gy=y@e
        gy.add_(self.gap_strength*diff/q.d2*yd[:,None]*q.d)
        mult=.5*self.lam_penalty*(ell+ab)
        do=mult*off/ab
        gy+=self.lam_penalty*yd[:,None]*(self.trace-q.d)+(self.lam_penalty*(y@(self.trace-q.d))-do.flatten())[:,None]*q.d
        g=gy.view(self.r,self.c,D)
        gw=p@g.mT+((self.beta*ell+mult)[:,None,:]*(w/absw)+(do-self.beta*signed)[:,None,:])
        h=w@g
        gu=2*((h*q.s).index_select(-1,q.sym.flatten()).view(*u.shape,N)@u.unsqueeze(-1)).squeeze(-1)
        grad=self.join(tangent(u,gu),gw)
        self.U.copy_(u)
        self.W.copy_(w)
        self.Y.copy_(y)
        self.P.copy_(p)
        self.G.copy_(y@y.T)
        self.dualY.copy_(yd)
        # Exact diagonal of the smoothed absolute-value curvature.
        self.curv=((self.beta*ell+mult)[:,None,:]*self.eps**2/absw**3).float()
        self.grad=grad
        self.loss=float(loss)
        self.err=1000*math.sqrt(float(err))
        self.tax=float(tax)
        self.ready=True
    def setup(self):
        u,w,y=self.U,self.W,self.Y
        # Per-weight-row principal block G_rr + (Y_r p_i)(Y_r p_i)^T.
        yy=y.view(self.r,self.c,D)
        gram=yy@yy.mT
        v=self.P@yy.mT
        blocks=gram[:,None]+v.unsqueeze(-1)*v.unsqueeze(-2)
        a=(w@yy).reshape(-1,D)
        uf=u.view(-1,N)
        H=2*(a@a.T)*(uf@uf.T)
        diag=H.diagonal()
        self.Hu.copy_((self.mu*(diag+diag.mean()*.02)).view_as(self.Hu))
        self.Hw.copy_(self.curv+self.mu*(gram.diagonal(dim1=-2,dim2=-1)[:,None,:]+.002))
        blocks.diagonal(dim1=-2,dim2=-1).add_(self.Hw)
        self.L.copy_(t.linalg.inv_ex(blocks.flatten(0,1))[0])
        diag.add_(self.Hu.flatten()+.003*diag+1.e-10)
        self.Pu.copy_(t.linalg.inv_ex(H)[0])
    def normal(self,v):
        q=self.prob
        u,w=self.U,self.W
        du,dw=self.split(v)
        du=tangent(u,du)
        dp=q.k('diff',u,du,q.ij,t.empty_like(self.P))
        dy=t.baddbmm(dw.mT@self.P,w.mT,dp).view(self.n,D)
        # d(Y'Y) = Y' dY + dY' Y. Never form the D-by-D differential.
        g=t.addmm(self.G@dy,self.Y@dy.T,self.Y)
        s=dy@self.d
        g+=(2*self.gap_strength/q.d2**2)*(self.dualY@s)*self.dualY[:,None]*self.d
        g=g.view(self.r,self.c,D)
        gu=q.k('adj',u,(w@g).contiguous(),q.sym,t.empty_like(u))
        return self.join(tangent(u,gu)+self.Hu*du,self.P@g.mT+self.Hw*dw)
    def pre(self,v):
        a,b=self.split(v)
        du=(self.Pu@a.view(-1,N)).view_as(a)
        dw=(self.L@b.reshape(-1,self.c,1)).view_as(b)
        return self.join(tangent(self.U,du),dw)
    def iteration(self):
        h=self.normal(self.S)
        alpha=self.dot/(self.S@h).clamp_min(1.e-35)
        self.X.add_(alpha*self.S)
        self.R.sub_(alpha*h)
        z=self.pre(self.R)
        rz=self.R@z
        self.S.mul_(rz/self.dot.clamp_min(1.e-35)).add_(z)
        self.dot.copy_(rz)
    def capture(self):
        stream=t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3):self.iteration()
        t.cuda.current_stream().wait_stream(stream)
        self.graph=t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph,stream=stream):self.iteration()
    def solve(self):
        self.setup()
        self.R.copy_(-self.grad)
        self.S.copy_(self.pre(self.R))
        self.dot.copy_(self.R@self.S)
        self.X.zero_()
        if os.getenv('LM_GRAPH','0')=='0':
            for k in range(self.cg):self.iteration()
            return self.X.double()
        if self.graph is None:
            self.capture()
            return self.solve()
        for k in range(self.cg):self.graph.replay()
        return self.X.double()
    def step(self):
        self.attempts+=1
        if not getattr(self,'ready',False):self.linearize()
        h=self.solve()
        u,w=self.split(h)
        norm=float(u.norm(dim=-1).max())
        if not math.isfinite(norm):raise RuntimeError('invalid PCG step')
        lin=-float(self.grad@h)
        pred=.5*(lin+float((self.Hu*u.square()).sum()+((self.Hw-self.curv)*w.square()).sum()))
        frac=min(1.,.35/max(1e-10,norm))
        un,wn=unit(self.u+frac*u),self.w+frac*w
        new=float(self.point(un,wn)[0])
        ratio=(self.loss-new)/max(1e-30,frac*(lin+frac*(pred-lin)))
        accept=ratio>.015 and new<self.loss
        if accept:
            self.u,self.w=un,wn
            self.accepted+=1
            self.ready=False
        self.last=dict(i=self.attempts,ok=self.accepted,fit=self.err,tax=self.tax,beta=self.beta,mu=self.mu,
           gain=ratio,max_row=norm,pred=pred,improve=self.loss-new)
        grow=4. if not accept else (1.7 if ratio<.25 else (.53 if ratio>.82 else 1.))
        self.mu=np.clip(self.mu*grow,1.e-8,20.).item()
        return accept
    def state(self):return cpu(self.u),cpu(self.w)
    def test(self):
        self.linearize()
        self.setup()
        t.manual_seed(105)
        v=t.randn_like(self.grad)
        a,b=self.split(v)
        v=self.join(tangent(self.u,a),b)
        a,b=self.split(v)
        eps=2e-7
        def f(k):return self.point(unit(self.u+k*a),self.w+k*b)[0]
        analytic=float(v@self.grad)
        finite=float((f(eps)-f(-eps))/(2*eps))
        vv=v.float()
        h=self.normal(vv)
        z=self.pre(h)
        s=self.pre(t.randn_like(vv))
        asym=float(abs(s@h-vv@self.normal(s))/((s@self.normal(s))*(vv@h)).sqrt())
        p=self.prob.project(self.u)
        dp=(self.prob.project(self.u+eps*a)-self.prob.project(self.u-eps*a))/(2*eps)
        dy=(self.w.mT@dp+b.mT@p).view(self.n,D)
        j=self.Y.double().T@dy
        predicted=.5*((j+j.T)**2).sum()+(self.Hu*a.square()).sum()+(self.Hw*b.square()).sum()+2*self.gap_strength*((self.dualY.double()@(dy@self.prob.d))/self.prob.d2)**2
        qerr=abs(float(predicted)-float(vv@h))/float(predicted)
        log('test',analytic=analytic,finite=finite,asym=asym,qerr=qerr,**stats())
        assert abs(analytic-finite)<1e-7 and asym<3e-5 and qerr<3e-5 and float(h@z)>0
def demo():
    p=Problem()
    u,w=source(9,127,48)
    rec=p.snap(u,w,'input')
    assert abs(rec['e_c_mHa']-12.759001548475)<1e-5
    solver=LM(p,u,w,beta=2.e-6,cg=96)
    solver.test()
    zero=clock()
    for i in range(90):
        solver.step()
        if i<10 or i%10==9:log('trial',elapsed=clock()-zero,**solver.last,**stats())
    p.snap(*solver.state(),'demo')
if __name__=='__main__':
    start()
    try:demo()
    finally:finish()








