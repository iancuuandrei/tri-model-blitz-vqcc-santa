# SPDX-License-Identifier: Apache-2.0
"""Prefix-only refinement with bounds at each line search and softer initial grid pressure."""
from deep142 import *
class Bounded(Lock):
    def fg(self,z):
        th,w=self.split(z)
        th.clamp_(self.lo,self.hi)
        f,g=super().fg(z)
        d,_=self.split(g)
        d.masked_fill_(((th<=self.lo)&(d>0))|((th>=self.hi)&(d<0)),0.)
        return f,g
def bounded(p,q,e,w,locked,car,stages=28,steps=50):
    a=Bounded(p,e,co.decode(q[76:],e),w,beta=1e-8)
    mid=gpu((np.tile(car[76:],(1,15))*64).astype(float))
    a.lo=(mid-32)*STEP;a.hi=(mid+31)*STEP
    a.x=a.join((mid+(gpu(q[76:])-mid+64).remainder(128)-64)*STEP,gpu(w))
    a.active[:,gpu(locked,t.bool)]=False
    free=int(a.active.sum());hist=[]
    for i in range(stages):
        a.solve(steps if i else 5*steps)
        hist.append(a.anchor())
        progress=(i+1)/stages
        target=round(free*np.sin(np.pi*.5*progress**1.25)**2)
        need=target-free+int(a.active.sum())
        if need:
            a.lock(a.nu-free+target,i)
            a.guide*=.035+1.6*progress**3
    assert not a.active.any()
    th,w=a.state()
    out=(np.rint(th/STEP)%128).astype('u1')
    assert np.array_equal(out[:,locked],q[76:,locked])
    assert np.array_equal(parity(out),np.tile(car[76:],(1,15)))
    q[76:]=out
    log('bounded',hist=hist,steps=a.it,free=free,snapped=a.anchor(),**stats())
    return q,w,hist
def rescue(p,prior):
    repair142.prefix_relax=bounded
    options=[]
    for path in Path('receipts').glob('*.wave.json'):
        row=json.loads(path.read_text())
        v=row['projection']
        if v['ccx'][0]!=276.5 or v['total']>=report(best(12))['projection']['total'] or len(row['layout'])<3:continue
        if row['best']['passed']:continue
        m=row['best']['metrics']
        if m['e2_mHa']<20.85 and m['e1_mHa']<20.25:
            options.append((m['e2_mHa'],v['total'],row['tag']))
    tested=set()
    for val,cost,tag in sorted(options):
        if done(2580) or len(tested)>=2:break
        if cost in tested:continue
        tested.add(cost)
        src=Path('exports/'+tag+'.npz')
        out=refine(p,src,prior,'b12_'+tag)
        if success(out) and not done(2570):
            loop(p,12,prior,2570,9271)
            break

