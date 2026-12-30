# SPDX-License-Identifier: Apache-2.0
from guard135 import start135,release135
from lm_engine import *
def push():
    start135()
    assert not t.backends.cuda.matmul.allow_tf32 and not t.backends.cudnn.allow_tf32
    p=Problem()
    latest=Path('runs/last.npz')
    if latest.exists():
        with np.load(latest) as a:u,w,elapsed=a['u'],a['w'],float(a['elapsed'])
    else:
        with np.load('runs/continuous/15_95_29.fit.npz') as a:u,w=a['u'],a['w']
        elapsed=51.21687059999931
    solver=LM(p,u,w,mu=6e-5)
    begin=clock()-elapsed
    for cut,beta,eps,cg in [(100,3e-7,5e-5,240),(280,1.3e-7,4e-5,272),(500,6e-8,3e-5,296),(720,2.5e-8,2e-5,336),(945,1e-8,1.5e-5,368)]:
        if elapsed>=cut:continue
        solver.beta,solver.eps,solver.cg=beta,eps,cg
        solver.ready=False
        solver.mu=min(solver.mu,6e-5)
        tick=0
        while clock()-begin<cut:
            solver.step()
            if clock()>tick:
                log("lm",elapsed=clock()-begin,**solver.last,**stats())
                tick=clock()+25
                assert peak()<1190000000
            if (ROOT/'halt').exists():break
        np.savez('runs/last.npz',u=cpu(solver.u),w=cpu(solver.w),elapsed=clock()-begin)
        p.snap(*solver.state(),'lm149_'+str(cut),elapsed=clock()-begin,beta=beta)
        if (ROOT/'halt').exists():break
    if clock()-begin>=945:Path('runs/lm149.done').write_text('complete')
    del solver,p
    release135('lm149')
if __name__=='__main__':push()

