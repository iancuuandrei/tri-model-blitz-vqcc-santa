# SPDX-License-Identifier: Apache-2.0
# Adapted from #149. FP32 global PCG, FP64 trust checks.
import guard157 as guard
guard.start()
from lm_engine import *
def push():
    p=Problem()
    latest=Path('work/push.npz')
    with np.load('inputs/CPU15.npz') as z:u,w,ed=z['U'],z['W'],z['tree_edges']
    elapsed=0.;mu=5e-5
    if latest.exists():
        with np.load(latest) as z:u,w,elapsed,mu=z['U'],z['W'],float(z['elapsed']),float(z['mu'])
    solver=LM(p,u,w,mu=mu)
    begin=clock()-elapsed
    log('deep_input',elapsed=elapsed,raw=p.error(solver.u,solver.w),**stats())
    for cut,beta,eps,cg in [(125,1.3e-7,4e-5,260),(300,6e-8,3e-5,296),(500,2.5e-8,2e-5,336),(675,1.0e-8,1.5e-5,368),(790,4e-9,1e-5,392)]:
        if elapsed>=cut:continue
        solver.beta,solver.eps,solver.cg=beta,eps,cg
        solver.ready=False;solver.mu=min(solver.mu,5e-5)
        tick=0
        while clock()-begin<cut and not guard.stopping():
            solver.step()
            if clock()>tick:
                log('lm',elapsed=clock()-begin,**solver.last,**stats())
                tick=clock()+20
                guard.atomic(latest,U=cpu(solver.u),W=cpu(solver.w),elapsed=clock()-begin,mu=solver.mu)
        guard.atomic(latest,U=cpu(solver.u),W=cpu(solver.w),elapsed=clock()-begin,mu=solver.mu)
        if guard.stopping():return
        p.snap(*solver.state(),'deep157_'+str(cut),elapsed=clock()-begin,beta=beta)
    Path('work/push.done').write_text('complete')
try:push()
finally:guard.done()
