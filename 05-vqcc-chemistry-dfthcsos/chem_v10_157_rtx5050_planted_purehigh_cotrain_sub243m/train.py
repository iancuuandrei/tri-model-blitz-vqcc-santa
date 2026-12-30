# SPDX-License-Identifier: Apache-2.0
"""Strict FP32 PCG. The reference v9 FP64 angular chart, anchors and trust ratios are retained."""
import guard157 as guard
from lockbase import *
import grids
from shared_residue import chart as inverse
from table import audit
class Planted(Lock):
    def __init__(self,p,ed,u,w,tag):
        super().__init__(p,ed,u,w,beta=5e-7)
        self.tag=tag
        _,stride,mid=grids.spec(tag)
        self.shared=tag.startswith('shared')
        self.pstart=int(np.flatnonzero(stride!=1)[0]) if stride.max()>1 else 75
        self.stride=gpu(stride)
        self.mid=gpu(mid[76:])
        initial,_,centers=inverse(u.reshape(-1,N),ed,mid[76:,:5]//64)
        self.x=self.join(gpu((initial+centers)*STEP),gpu(w))
        self.dither=t.zeros_like(self.active,dtype=t.float64)
        self.hbanks=(76+self.n+15)//16
        self.off=gpu(np.arange(stride.max()))[:,None,None]
        self.bank=gpu((76+np.arange(self.n))//16,t.long)
        self.rounded_alt=0
        self.updated=0
        u1,_=self.chart.forward(self.split(self.x)[0])
        assert np.max(abs(abs((cpu(u1)*u.reshape(-1,N)).sum(1))-1))<2e-12
    def choose(self,v,h):
        # Exhaustive weighted closest point on each legal signed chart, one
        # residue per (bank,edge). If a word is frozen its residue is immutable.
        if self.pstart==75:return
        sl=slice(self.pstart,75)
        step=self.stride[sl]
        x=v[:,sl]-self.mid[:,sl]
        r=self.off%step
        y=(x-r)/step
        cand=t.clamp(y.round(),-32/step,32/step-1)*step+r
        penalty=h[:,sl]*(x-cand).square()
        penalty.masked_fill_((~self.active[:,sl]) & (r!=self.dither[:,sl]),t.inf)
        cost=t.nn.functional.pad(penalty,(0,0,76,16*self.hbanks-76-self.n)).view(len(r),-1,16,len(step)).sum(2)
        if self.shared:
            cost=cost.view(len(r),-1,len(step)//5,5).sum(2)
            opt=cost.argmin(0).repeat(1,len(step)//5)
        else:opt=cost.argmin(0)
        new=(opt[self.bank]%step)
        self.updated+=int((new!=self.dither[:,sl]).sum())
        assert not bool(((new!=self.dither[:,sl])&~self.active[:,sl]).any())
        self.dither[:,sl]=new
    def lock(self,target,j):
        th,w=self.split(self.x)
        u,aux=self.chart.forward(th)
        h=stiffness(th,w,self.chart.ed,u,aux[0])
        v=th/STEP
        self.choose(v,h)
        # Exact derivative of ||M - Y'Y||^2 at the current iterate,
        # two-point quadratic comparison using the Schur curvature.
        y=(w.mT@self.p.project(u.view(self.r,self.b,N))).reshape(-1,D)
        resid=t.addmm(self.p.M,y.T,y,beta=-1.)
        s=(w@(y@resid).view(self.r,self.c,D))
        gu=8*((s*self.p.s).index_select(-1,self.p.sym.flatten()).view(self.n,N,N)@u.unsqueeze(-1)).squeeze(-1)
        grad=self.chart.backward(gu,aux)
        # Use pure stiffness on the primary ladder. Adaptive arms use curvature per tick, which
        # reduces exactly to descending Schur stiffness.
        priority=h if self.tag in ('P7_m16_35','P9_mix_35','P11_sota_35') else h*self.stride.square()
        tail_phase=self.tag=='suffix_first_35' and target<=self.n*(75-self.pstart)
        if tail_phase:priority=priority*(self.stride>1)
        more=target-(self.nu-int(self.active.sum()))
        eligible=self.active&(self.stride>1) if tail_phase else self.active
        vals,ix=t.topk(priority.masked_fill(~eligible,-1).flatten(),more,sorted=False)
        assert bool((vals>=0).all())
        z=(v-self.mid-self.dither)/self.stride
        def grid(z):
            bounded=t.clamp(z,-32/self.stride,32/self.stride-1)
            return self.mid+self.dither+t.where(self.stride>1,bounded,z)*self.stride
        a,b=grid(z.floor()),grid(z.ceil())
        da,db=(a-v)*STEP,(b-v)*STEP
        q=t.where(da*(grad+h*da)<=db*(grad+h*db),a,b)
        self.rounded_alt+=int((q!=grid(z.round())).flatten()[ix].sum())
        self.active.view(-1)[ix]=False
        th.view(-1)[ix]=q.view(-1)[ix]*STEP
        rate=min(.15,max(.001,.008*(target/self.nu/.02)**.74))
        self.guide=.25*rate*h*(priority/(priority+vals.min().clamp_min(1.e-20)))**2*self.active
    def save_stage(self,path,j,counts):
        th,w=self.state()
        active=cpu(self.active)
        assert np.max(abs((th/STEP-np.rint(th/STEP))[~active]),initial=0.)<2e-10
        assert np.isfinite(th).all() and np.isfinite(w).all()
        guard.atomic(path,theta=th,w=w,active=active,edges=self.chart.ed,stage=j,counts=counts,dither=cpu(self.dither),alt=self.rounded_alt,updates=self.updated,it=self.it,lm=self.lm)
def run_arm(p,tag,front,tail,steps):
    name,stride,mid=grids.spec(tag)
    if name.startswith('15'):
        assert Path('work/push.done').exists()
        orig=Path('runs/continuous/15_95_29.npz')
        source=orig if orig.exists() else orig.with_name('15_95_29_high.npz')
        ed=np.load('inputs/CPU15.npz')['tree_edges']
    else:
        source=Path('inputs/continuous/'+name+'.npz')
        ed=np.load('inputs/'+{'11_127_35':'tree_stiffpack','11_127_37':'tree_stiffpack_37','12_111_35':'tree12'}[name]+'.npy')
    with np.load(source) as z:u,w=z['U'],z['W']
    job=Planted(p,ed,u,w,tag)
    counts=np.rint(np.r_[np.geomspace(12,15000,front),np.geomspace(15000,job.nu,tail+1)[1:]]).astype(int)
    if tag=='suffix_first_35':
        limit=job.n*(75-job.pstart)
        counts=np.rint(np.r_[np.geomspace(32,limit,front),limit+np.geomspace(15,job.nu-limit,tail)]).astype(int)
    for i in range(1,len(counts)):counts[i]=max(counts[i-1]+1,counts[i])
    assert counts[-1]==job.nu
    path=Path('work')/(tag+'.npz')
    first=1
    if path.exists():
        with np.load(path) as z:
            assert np.array_equal(ed,z['edges']) and np.array_equal(counts,z['counts'])
            job.x=job.join(gpu(z['theta']),gpu(z['w']))
            job.active=gpu(z['active'],t.bool)
            job.dither=gpu(z['dither'])
            job.rounded_alt=int(z['alt']);job.updated=int(z['updates'])
            job.it=int(z['it']);job.lm=int(z['lm'])
            first=int(z['stage'])+1
    log('input',tag=tag,first=first,source=str(source),sha256=sha(source),front=front,tail=tail,steps=steps,beta=job.beta,**job.measure(),**stats())
    start=clock()
    milestones=set(np.rint(np.linspace(2,front,12)).astype(int))|{front+tail//3,front+tail*2//3,len(counts)-1}
    if tag=='suffix_first_35':milestones.update(np.rint(np.linspace(front+2,len(counts)-1,10)).astype(int))
    for j in range(first,len(counts)+1):
        if guard.stopping():return
        target=int(counts[j-1])
        job.lock(target,j)
        job.solve((steps if j<=front else int(steps*.78)) if j<len(counts) else max(400,steps*3))
        if j in milestones and not guard.stopping():job.polish(3,60)
        if tag=='suffix_first_35' and j<=front:
            assert bool(job.active[:,:job.pstart].all())
            if j==front:
                assert not bool(job.active[:,job.pstart:].any())
                job.polish(8,94)
                job.save_stage(Path('work/suffix_only_35.npz'),j,counts)
        assert job.nu-int(job.active.sum())==target
        if j%5==0 or j==1 or j==len(counts) or guard.stopping():
            job.save_stage(path,j,counts)
            if guard.stopping():return
        if j%15==0 or j in (1,len(counts),front):
            log('lock',tag=tag,j=j,locked=target,alt=job.rounded_alt,updates=job.updated,elapsed=clock()-start,it=job.it,lm=job.lm,**job.measure(),**stats())
    assert not job.active.any()
    th,w=job.state()
    q=grids.endpoint(th,ed,tag)
    assert not np.any((q-job.dither.cpu().numpy()).astype(int)&(stride-1))
    guard.atomic('work/'+tag+'_h2.npz',q=q,w=w,edges=ed)
    log('locked',tag=tag,**job.measure(),**stats())
def main():
    guard.start()
    try:
        p=Problem()
        for arg in sys.argv[1:]:
            tag,front,tail,steps=arg.split(',')
            if guard.stopping():break
            run_arm(p,tag,int(front),int(tail),int(steps))
            flush()
    finally:guard.done()
if __name__=='__main__':main()




