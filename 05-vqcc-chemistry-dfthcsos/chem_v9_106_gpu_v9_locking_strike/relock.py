# SPDX-License-Identifier: Apache-2.0
"""Accelerated warm quantization with projected global orbital Gram metric.
Higher-weight guide begins before the first irreversible lock. Threshold
follows the moving stiffness quantile. The guide vanishes at every word.
"""
from v9_lock import *
class Relock(Lock):
    def metric(self):
        super().metric()
        if not self.global_pre or self.frac>.14:
            self.B=None
            return
        U=self.u0.view(-1,N).float()
        g=(self.w0.float()@self.y0.view(self.r,self.c,D)).view(-1,D)
        H=2*(U@U.T)*(g@g.T)
        diag=H.diagonal()
        # Damping grows as the active span ceases to be close to full.
        diag.add_((.009+.25*math.sqrt(self.frac))*diag+.00012*diag.mean())
        self.B=t.linalg.inv_ex(H)[0]
        th,_=self.split(self.x)
        J=basis(th,self.chart.ed).float()
        d0=(diag.view(-1,1)*self.diag).sqrt()*self.amp.sign()
        self.K=J*d0.float()[:,:,None]
    def pre(self,v):
        x=super().pre(v)
        if self.B is None:return x
        a,_=self.split(v)
        b,_=self.split(x)
        h=(self.K.mT@a.float()[:,:,None]).squeeze(-1)
        h=(self.K@(self.B@h)[:,:,None]).squeeze(-1)
        b.mul_(.22).add_(h,alpha=.78)
        return x
    def schur(self,refresh):
        th,w=self.split(self.x)
        u,aux=self.chart.forward(th)
        if refresh or self.h is None:
            self.h=stiffness(th,w,self.chart.ed,u,aux[0])*.25
            self.prevamp=aux[0].square()
        return self.h*((aux[0].square()+1.e-16)/(self.prevamp+1.e-16)).clamp(.05,20)
    def warm(self,scale,duration):
        self.frac=0.
        for j in range(7):
            h=self.schur(j%2==0)
            k=t.topk(h.flatten(),480).values[-1]
            self.guide=scale*10**(-5.+.49*j)*h*(h/(h+.08*k))
            self.solve(duration)
            if j in (0,3,6):log('warm',j=j,**self.measure())
    def lock(self,target,j):
        self.frac=target/self.nu
        th,w=self.split(self.x)
        h=self.schur(j%5==1)
        v=th/STEP
        q=v.round()
        more=target-(self.nu-int(self.active.sum()))
        priority=h*(1.015-2*(v-q).abs()).clamp_min(.005)**self.conf
        priority.masked_fill_(~self.active,-1)
        vals,ix=t.topk(priority.flatten(),more,sorted=False)
        self.active.view(-1)[ix]=False
        th.view(-1)[ix]=q.view(-1)[ix]*STEP
        k=vals.min().clamp_min(1.e-20)
        rate=self.rate*min(.13,max(.00028,.0048*(self.frac/.03)**.83))
        self.guide=rate*h*(h/(h+.48*k))**2*self.active
def experiment(p,r,tag,treefile,stages,steps,beta,rate,conf,glob,warm,src=None):
    zero=clock()
    u,w,o=load_wave(r)
    if treefile=='archived':ed=np.load(A/'runs/T167_archived/edges.npy')
    elif treefile=='new':ed=select(u,w,o,p,tag)
    elif treefile=='native':ed=np.load(A/'runs/T212_native/edges.npy')
    else:ed=np.array(json.loads(Path('runs/'+treefile+'.tree.json').read_text())['edges'])
    if treefile!='new':save('runs/'+tag+'.tree.json',dict(edges=ed.tolist(),source=treefile))
    job=Relock(p,ed,u,w,beta)
    job.global_pre=glob
    job.conf,job.rate=conf,rate
    job.eps=6e-5
    job.frac=0.
    log('variant',tag=tag,stages=stages,steps=steps,beta=beta,rate=rate,conf=conf,glob=glob,warm=warm)
    if warm:job.warm(rate,warm)
    start=1
    counts=np.rint(np.geomspace(8,job.nu,stages)).astype(int)
    for i in range(1,len(counts)):counts[i]=max(counts[i-1]+1,counts[i])
    if src:
        with np.load('runs/'+src+'.npz') as z:
            assert np.array_equal(ed,z['edges'])
            job.x=job.join(gpu(z['theta']),gpu(z['w']))
            job.active=gpu(z['active'],t.bool)
            count=int((~job.active).sum())
            start=int(np.searchsorted(counts,count,side='right'))+1
    for j in range(start,stages+1):
        target=int(counts[j-1])
        job.lock(target,j)
        budget=steps if target<job.nu*.14 else int(.72*steps)
        job.solve(budget if j<stages else 410)
        if j in (2,stages//4,stages//2,2*stages//3,4*stages//5,stages-1):
            job.polish(3 if steps>90 else 1,70)
        if j%20==0 or j in (1,stages):
            job.checkpoint(tag,j)
            rec=job.measure()
            log('lock',tag=tag,j=j,locked=target,elapsed=clock()-zero,it=job.it,lm=job.lm,evals=job.evals,**rec,**stats())
            assert peak()<850000000
            if j%60==0 and j<stages:job.checkpoint(tag+str(j),j)
            if (ROOT/'halt').exists():return
if __name__=='__main__':
    args=sys.argv
    start()
    try:
        experiment(Problem(),int(args[1]),args[2],args[3],int(args[4]),int(args[5]),float(args[6]),
                 float(args[7]),float(args[8]),int(args[9]),int(args[10]),*args[11:])
    finally:finish()
