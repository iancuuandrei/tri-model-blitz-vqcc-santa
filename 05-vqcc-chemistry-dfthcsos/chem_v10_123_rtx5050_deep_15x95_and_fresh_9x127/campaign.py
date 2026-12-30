# #123 respond at LM boundaries to a request to release CUDA.
# SPDX-License-Identifier: Apache-2.0
"""One sequential GPU owner. Each solver is discarded before changing shape."""
from lm_engine import *
def fit(prob,u,w,stage,budget,schedule,interval=60,mu=.0001):
    solver=LM(prob,u,w,mu=mu)
    zero=clock()
    nextlog=zero
    snap=zero+interval
    count=0
    for end,beta,eps,cg in schedule:
        solver.beta,solver.eps,solver.cg=beta,eps,cg
        solver.ready=False
        while clock()-zero<budget*end:
            if Path('halt').exists():return solver.state()
            solver.step()
            now=clock()
            if now>=nextlog:
                log('lm',shape=list(w.shape),stage=stage,elapsed=now-zero,cg=cg,eps=eps,**solver.last,**stats())
                nextlog=now+20
            if now>snap and zero+end*budget-now>12:
                prob.snap(*solver.state(),stage,elapsed=now-zero,steps=solver.attempts,beta=beta)
                snap=clock()+interval
            if Path('end_stage').exists():
                Path('end_stage').unlink()
                result=solver.state()
                prob.snap(*result,stage,elapsed=clock()-zero,steps=solver.attempts,beta=beta)
                return result
        prob.snap(*solver.state(),stage,elapsed=clock()-zero,steps=solver.attempts,beta=beta)
        snap=clock()+interval
    return solver.state()
def bestfit(*shape):
    key='_'.join(map(str,shape))+'.fit.npz'
    path=Path('checkpoints')/key
    if not path.exists():path=Path('restart')/key
    with np.load(path) as z:
        return z['u'],z['w']
def shrink(p,u,w,c,rounds=10,blend=1.):
    raw=p.error(gpu(u),gpu(w))
    z=covariance(u,w,c,p.target,rounds)
    if blend<1: z=blend*z+(1-blend)*w
    after=p.error(gpu(u),gpu(z))
    log('covariance',shape=list(z.shape),before=raw,after=after,sweeps=rounds,blend=blend)
    return z
def control(p):
    u,w=source(9,127,48)
    u,w=fit(p,u,w,'polish48',265,[(.6,1.e-6,4e-4,188),(1.,1.e-6,1.3e-4,220)])
    for c,seconds in [(46,175),(45,290),(44,320)]:
        flush()
        w=shrink(p,u,w,c)
        p.snap(u,w,f'shrink{c}')
        u,w=fit(p,u,w,f'control{c}',seconds,[(.20,7e-6,5e-4,90),(.79,1e-6,3e-4,168),(1.,1e-6,1.1e-4,192)])
def warm(p):
    u,w=source(15,95,29)
    p.snap(u,w,'input')
    w=shrink(p,u,w,29,5,.3)
    u,w=fit(p,u,w,'warm15',420,[(.18,4e-6,4e-4,108),(.84,1.e-6,3.e-4,152),(1.,1e-6,1.2e-4,196)])
    flush()
    w=shrink(p,u,w,29,6,.25)
    fit(p,u,w,'deep15',290,[(.65,1e-6,2.4e-4,224),(1.,1e-6,1.e-4,240)])
def main():
    p=Problem()
    for arg in sys.argv[1:]:
        globals()[arg](p)
        flush()
if __name__=='__main__':
    start()
    try:main()
    finally:finish()



