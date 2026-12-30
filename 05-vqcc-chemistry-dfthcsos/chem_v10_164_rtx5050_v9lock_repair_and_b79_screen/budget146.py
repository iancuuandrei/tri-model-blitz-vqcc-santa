# SPDX-License-Identifier: Apache-2.0
"""Sensitivity run with the #146 first-pass step schedule and discrete sweep limits."""
import campaign164 as driver
from v9_lock_repaired import *
from discrete import Grid
from table import gauge
class Budget146(Lock):
    def cycle(self,tag,cycle,stages,steps,partial=None):
        if cycle!=1 or self.gentle:
            return super().cycle(tag,cycle,stages,steps,partial)
        if tag.startswith('budget_'):assert stages==320 and steps==(200 if self.c==48 else 240)
        n=self.start_free=self.nu
        self.flips=self.refresh_count=0
        if partial:self.flips,self.refresh_count=partial[2],partial[0]
        zero=clock()
        counts=np.rint(np.geomspace(15,n,stages)).astype(int)
        for i in range(1,len(counts)):counts[i]=max(counts[i-1]+1,counts[i])
        for j,count in enumerate(counts,1):
            if partial and j<=partial[0]:continue
            self.lock(int(count),j)
            budget=steps if count<n*.12 else int(.85*steps)
            self.solve(budget if j<stages else 640)
            if j in [1,stages//6,stages//3,stages//2,2*stages//3,4*stages//5,9*stages//10,stages-1]:
                self.polish(5,84)
            assert int(self.active.sum())==n-count
            if j%10==0 or j==1:
                if j<stages:self.checkpoint(tag,j)
                log('locking',tag=tag,cycle=cycle,j=j,stages=stages,locked=int(count),
                    flips=self.flips,schur=self.refresh_count,it=self.it,lm=self.lm,
                    elapsed=clock()-zero,tilted_mHa=self.anchor(),**stats())
        assert self.refresh_count==stages
        self.bcd(10)
        self.checkpoint(tag,stages)

def grid146(job,tag,ns):
    th,w=job.state()
    ed=job.chart.ed
    q=gauge((np.rint(th/STEP).astype(int)%128).astype('u1'),ed)
    flush()
    g=Grid(job.p,((q.astype(int)+64)%128-64),w,ed)
    g.canonical=True
    g.mid=t.zeros_like(g.q)
    for i,n in enumerate([8,6,6,5,4]):
        g.refit(5,.50 if not i else .82)
        moves=[]
        for j in range(n):
            moves.append(g.sweep(j%2==1))
            if j>0 and not any(a for a,b in moves[-2:]):break
        log('grid146',tag=tag,i=i,moves=moves,**stats())
    g.refit(10,.95)
    q=(np.rint(cpu(g.q)).astype(int)%128).astype('u1')
    w=cpu(g.w)
    del g
    flush()
    return q,w
if __name__=='__main__':
    driver.Lock=Budget146
    driver.grid=grid146
    driver.main()

