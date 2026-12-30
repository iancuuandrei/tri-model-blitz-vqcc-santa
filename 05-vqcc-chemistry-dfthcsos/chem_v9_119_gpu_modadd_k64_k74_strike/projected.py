# SPDX-License-Identifier: Apache-2.0
"""Bound-constrained refinement for #119. Freeze each column's sign after
a signed burn-in. Project W steps onto the nonnegative orthant. The exact
gap correction and the final right rotations then restore signed weights."""
from banks import *
class Positive(Bank):
    def begin(self):
        u,w=self.state()
        w=w*np.where(w.sum(1,keepdims=True)>=0,1.,-1.)
        w=np.maximum(w,0)*w.sum(1,keepdims=True).clip(min=0)/np.maximum(np.maximum(w,0).sum(1,keepdims=True),1e-18)
        self.replace(w)
        self.eta=0.
        self.beta=0.
    def pg(self,g):
        gw=self.split(g)[2]
        w=self.split(self.x)[2]
        act=(w<=0)&(gw>0.)
        g0=g.clone()
        self.split(g0)[2].masked_fill_(act,0.)
        return g0,act
    def polish(self,steps):
        self.begin()
        self.hist.clear()
        for k in range(steps):
            if k%95==0:
                self.anchor()
                val,g=self.fg(self.x)
                f=float(val)
            g0,act=self.pg(g)
            d=self.hist.apply(g0,self.pre)
            w=self.split(self.x)[2]
            for i in range(2):
                if i:d=self.pre(g0)
                wd=self.split(d)[2]
                wd.masked_fill_(act|((w<=0)&(wd>0)),0.)
                slope=float(d@g)
                if slope>0 and math.isfinite(slope):
                    for j in range(16):
                        a=.5**j
                        z=self.x-a*d
                        self.split(z)[2].clamp_min_(0)
                        val,ng=self.fg(z)
                        new=float(val)
                        if new<f-.00001*a*slope:break
                    else:
                        self.hist.clear()
                        continue
                    break
                self.hist.clear()
            else:break
            if float(self.hist.insert(z-self.x,ng-g,self.pre))<=0:self.hist.clear()
            self.x,f,g=z,new,ng
            self.it+=1

def publish(job,tag,trace,index,start):
    file=ROOT/'checkpoints'/(tag+'.npz')
    z=payload(file)
    ra,rc,rk=relax_psd_span(z['U'],job.r*job.c)
    s=job.s
    rec=dict(tag=tag,source=s['source'],source_sha256=s['source_sha256'],sha256=sha(file),trace=trace,selected=index,
             **trace[index],relax_all_psd_mHa=ra,relax_rc_psd_mHa=rc,rank=rk,elapsed=clock()-start)
    save(file.with_suffix('.json'),rec)
    log('endpoint',**{k:v for k,v in rec.items() if k!='trace'})
    return rec
def projected(p,r,K,mode,source):
    tag=f'{r}_K{K}_{mode}_{source}_v3'
    t0=clock()
    s=seed(r,K,mode,source,True)
    job=Positive(p,s)
    u,w=job.state()
    log('initial',tag=tag,e2=p.error(gpu(u),gpu(w)),infile=s['source'],digest=s['source_sha256'])
    if source!='deep':job.replace(covariance(u,w,job.c,p.target,5))
    trace=[]
    best=(True,float('inf'))
    for i,(eta,steps) in enumerate([(0,0),(1.2e-5,145),(3.1e-5,145),(0.,155),(0.,190),(0.,220)]):
        job.eta=eta*(1+(74-K)/20)
        job.eps=3e-5
        if i>=3:job.polish(steps)
        elif i:job.solve(steps)
        u,w,o,m=job.correct(spin=70 if i<3 else 36,n=240)
        log('cycle',tag=tag,i=i,elapsed=clock()-t0,**m,**stats())
        trace.append(m)
        if i>=2:
            key=m['lambda_eff']>=47.,m['e2_mHa']
            if key<best:
                best=key
                job.export('checkpoints/'+tag+'.npz',u,w,o)
                marked=i
            if i>=3 and not best[0]:break
        assert peak()<850000000
    return publish(job,tag,trace,marked,t0)

def main():
    p=Problem()
    for K in (74,64,48):
        for mode in MODES:
            for r in (15,24):
                prefix=f'{r}_K{K}_{mode}'
                files=list(Path('checkpoints').glob(prefix+'_*.json'))
                if files and min(json.loads(f.read_text())['lambda_eff'] for f in files)<47.:continue
                source='deep' if list(S116.glob(f'deep_{SHAPES[r]}_K{K}_{mode}_*.npz')) else 'fresh'
                projected(p,r,K,mode,source)
                flush()
                if Path('halt').exists():return
if __name__=='__main__':
    start()
    try:main()
    finally:finish()


