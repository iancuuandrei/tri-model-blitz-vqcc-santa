# SPDX-License-Identifier: Apache-2.0
from lm_engine import *
def push(r,seconds):
    file=ROOT.parent/'chem_v9_105_gpu_lm_shape_strike'/'checkpoints'/('15_95_29.npz' if r==15 else '24_63_24.npz')
    meta=json.loads(file.with_suffix('.json').read_text())
    assert sha(file)==meta['sha256']
    with np.load(file) as z:u,w=z['U'],z['W']
    p=Problem()
    zero=clock()
    log('original',file=str(file),sha=sha(file),e2=p.error(gpu(u),gpu(w)))
    for i,(end,beta,eps,cg,mix) in enumerate([(.18,1.3e-7,1.5e-4,212,.23),(.4,6e-8,8e-5,240,0),(.62,2e-7,1.1e-4,195,.24),(.81,4e-7,7e-5,228,0),(1.,6e-7,4e-5,250,.1)]):
        if mix:
            z=covariance(u,w,w.shape[-1],p.target,7)
            w=mix*z+(1-mix)*w
        lm=LM(p,u,w,mu=2e-5,beta=beta,cg=cg)
        lm.eps=eps
        nextlog=clock()
        while clock()-zero<seconds*end:
            lm.step()
            if clock()>nextlog:
                log('lm',elapsed=clock()-zero,**lm.last,**stats())
                nextlog=clock()+38
            if Path('endpush').exists():break
        u,w=lm.state()
        rec=p.snap(u,w,'lm111_'+str(i),elapsed=clock()-zero,steps=lm.attempts,beta=lm.beta)
        wc,o,m=p.chem.correct(u,w)
        np.savez('runs/c%d_%d.npz'%(r,i),U=u,W=wc,H2_I=o,**m,e2=p.error(gpu(u),gpu(wc)))
        del lm
        flush()
        assert peak()<850000000
        if Path('endpush').exists():break
if __name__=='__main__':
    start()
    try:push(int(sys.argv[1]),int(sys.argv[2]))
    finally:finish()
