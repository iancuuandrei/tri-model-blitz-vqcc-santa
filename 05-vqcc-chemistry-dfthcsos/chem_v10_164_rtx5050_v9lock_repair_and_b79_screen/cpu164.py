# SPDX-License-Identifier: Apache-2.0
"""Bounded CPU diagnostic when the GPU is busy. Separate from RTX receipts.
Uses the #159 matrix-free residual, rank-constrained W block minimization,
a damped angular Gauss-Newton solve and the repaired progressive rule.
"""
from working_set import limit_rss,peak_rss
limit_rss(202)
import gc,subprocess
from cpu159 import *
import coupled as co
from chemistry import Chemistry,density,tensor,rotate
from table import gauge,export
from shared_residue import plan
from joint_tree_1body import solve_one
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
class CPU(ExactLockCPU):
    def pull(self,y):
        y=y.reshape(self.r,self.c,D)
        th,w=self.split(self.x)
        gu=np.empty((self.n,N))
        gw=np.empty_like(w)
        for i in range(self.r):
            gp=w[i].astype('f')@y[i]
            gw[i]=self.p0_f32[i]@y[i].T
            gu[i*self.b:(i+1)*self.b]=2*np.einsum('bij,bj->bi',full(gp),self.u0[i])
        return self.join(forward_all(th,self.edges,gu)[-1]*self.active,gw)
    def lock_one(self,count):
        th,w=self.split(self.x)
        self.anchor()
        h=2*schur_stiffness_cpu(th,w,self.edges,self.u0,self.amp)
        g=self.split(self.pull(self.y0_f32@self.e0_f32))[0]
        v=th/STEP
        lo=np.floor(v)
        hi=np.ceil(v)
        def price(q):
            d=q*STEP-th
            return g*d+.5*h*d*d
        a,b=price(lo),price(hi)
        q=np.where(a<=b,lo,hi)
        confidence=np.where(lo==hi,1,np.minimum(1,abs(b-a)/(.5*STEP**2*h+1e-30)))
        prior=np.where(self.active,h*(.025+confidence)**.67,-1)
        n=count-(self.nu-int(self.active.sum()))
        ix=np.argpartition(prior.ravel(),-n)[-n:]
        d=q*STEP-th
        self.residual.flat[ix]=(abs(g*d)+.5*h*d*d).flat[ix]
        self.flips+=int(np.sum((q!=np.rint(v)).flat[ix]))
        self.active.flat[ix]=False
        th.flat[ix]=q.flat[ix]*STEP
        weight=min(.078,max(.00045,.004*(count/self.nu/.02)**.74))
        self.guide=.5*weight*h*(h/(h+max(prior.flat[ix].min(),1e-20)))**3*self.active
    def lm(self,cg=5):
        self.anchor()
        self.metric()
        start,grad=self.fg(self.x)
        th,w=self.split(self.x)
        y=self.y0_f32
        gram=y@y.T
        a=np.cos(th)
        b=np.sin(th)
        soft=np.hypot(w,self.eps)
        diag=self.beta*soft.sum(1)[:,None,:]*self.eps**2/soft**3
        shift=2*self.guide*np.maximum(0,np.cos(128*th))+.0004/np.maximum(self.diag,1e-15)
        def normal(z):
            dt,dw=self.split(z)
            du=np.zeros((self.n,N))
            for k,(i,j) in enumerate(self.edges):
                v=du[:,i].copy()
                s=self.amp[:,k]*dt[:,k]
                du[:,i]=v*a[:,k]-s*b[:,k]
                du[:,j]=v*b[:,k]+s*a[:,k]
            du=du.reshape(self.r,self.b,N)
            dy=np.empty_like(y)
            for i in range(self.r):
                u=self.u0[i]
                dp=(u[:,I]*du[i][:,J]+du[i][:,I]*u[:,J])*SCALE
                dy[i*self.c:(i+1)*self.c]=dw[i].astype('f').T@self.p0_f32[i]+w[i].astype('f').T@dp.astype('f')
            g=gram@dy+(y@dy.T)@y
            return self.pull(g)+self.join(shift*dt,(diag+.00001)*dw)
        r=-grad
        z=self.pre(r)
        dot=r@z
        step=np.zeros_like(z)
        for _ in range(cg):
            hz=normal(z)
            a1=dot/max(1e-30,z@hz)
            step+=a1*z
            r-=a1*hz
            nxt=self.pre(r)
            new=r@nxt
            z=nxt+(new/max(1e-30,dot))*z
            dot=new
        self.split(step)[0].clip(-.18,.18,out=self.split(step)[0])
        for scale in [1.,.5,.25,.125]:
            trial=self.x+scale*step
            if self.fg(trial)[0]<start:
                self.x=trial
                return True
        return False
    def bcd(self,n=6):
        th,w=self.split(self.x)
        u=forward_all(th,self.edges)[0]
        w=co.exact_refit(u,w,self.M_mmap,n)
        self.x=self.join(th,w)
    def run(self,tag):
        self.residual=np.zeros_like(self.active,dtype=float)
        timer=time.monotonic()
        for j in range(1,4):
            self.flips=0
            if j>1:
                k=round(self.nu*(.18 if j==2 else .20))
                self.active.flat[np.argpartition(self.residual.ravel(),-k)[-k:]]=True
                self.guide.fill(0)
                self.bcd()
                self.lm()
                self.solve(8)
            n=self.active.sum()
            schedule=np.rint(np.geomspace(32 if j==1 else 120,n,24 if j==1 else 8)).astype(int)
            for stage,c in enumerate(schedule,1):
                self.lock_one(self.nu-n+c)
                if c<n:self.solve(6 if j==1 else 4)
                if stage==len(schedule)//2:self.lm()
                print(tag,j,stage,int(c),self.flips,round(time.monotonic()-timer,2),peak_rss(),flush=True)
                if P('cpu_stop').exists():return
            self.bcd(15)
            th,w=self.split(self.x)
            assert not self.active.any()
            np.savez('runs/'+tag+f'_p{j}.npz',theta=th,w=w,edges=self.edges)
            measure(tag+f'_p{j}',th,w,self.edges)
            gc.collect()
def measure(tag,th,w,ed):
    raw=Chemistry()
    q=gauge((np.rint(th/STEP).astype(int)%128).astype('u1'),ed)
    u=co.decode(q,ed).reshape(*w.shape[:2],N)
    y=tensor(u,w)
    d=density(raw.base,lambda z:(y@z)@y,raw.d,n=800)
    o=-(y@d).reshape(len(w),-1)
    w,o=rotate(w,o,n=80)
    y=tensor(u,w)
    H=raw.base-full(o.ravel()@y)
    one,o,_=solve_one(H,ed,np.zeros((N,5),int),plan(0),w,o,y,raw.g0,seed=401,rounds=90,limit=1.e6)
    q=np.vstack((one,q)).astype('u1')
    path=export(tag,q,ed,w,o,'exports')
    subprocess.run([sys.executable,'-u','-B','replay164.py',str(path)],check=True)
    rec=json.loads((ROOT/'receipts'/(tag+'.raw.json')).read_text())
    if not rec['chemistry_pass'] and rec['e2_mHa']<20.5:
        wh,oh=co.gap_retract(raw,y,w,o)
        after=export(tag+'_retract',q,ed,wh,oh,'exports')
        subprocess.run([sys.executable,'-u','-B','replay164.py',str(after)],check=True)
P=Path
if __name__=='__main__':
    seed=sys.argv[1]
    with np.load(ROOT/'inputs'/(seed+'.npz'),allow_pickle=False) as z:
        u,w=z['U'],z['W']
    name='_'.join(map(str,w.shape))
    if name.startswith('9_'):ed=np.array(json.loads((ROOT/'runs'/(name+'.tree.json')).read_text())['edges'])
    else:
        with np.load(ROOT/'inputs'/('old'+name+'.npz'),allow_pickle=False) as z:ed=z['tree_edges']
    th=co.angles(u.reshape(-1,N),ed)
    M=np.load(ROOT/'M.npy',mmap_mode='r')
    CPU(M,ed,th,w,beta=2e-7).run('cpu_'+name)
    
    
