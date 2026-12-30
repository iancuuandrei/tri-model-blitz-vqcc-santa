# SPDX-License-Identifier: Apache-2.0
"""Adaptive long signed trajectory and budget-aware LM changes."""
from showdown import *
def signed(p,u,w,stage,budget,beta,eps=7e-5):
    solver=Continuation(p,u,w,cone=False,beta=beta,eps=eps,mem=22)
    solver.monitor=True
    u,w=solver.solve(budget,stage)
    del solver
    flush()
    rec=p.snap(u,w,stage,beta=beta)
    return u,w,rec
def deep(p,shape,seconds):
    start_time=clock()
    name='deep_'+key(shape)
    u,w=bestfit(*shape)
    log('extension',shape=list(shape),budget=seconds)
    def remaining(end):return max(2,seconds*end-(clock()-start_time))
    u,w,v=signed(p,u,w,name+'_run',remaining(.54),1e-6)
    if v['lambda_eff']>46.99:beta=1.5e-6
    elif v['lambda_eff']>46.964:beta=1.e-6
    elif v['lambda_eff']>46.947:beta=7.5e-7
    else:beta=5.e-7
    u,w=fit(p,u,w,name+'_LM',remaining(.63),[(1.,beta,7e-5,108)],interval=58)
    flush()
    u,w,v=signed(p,u,w,name+'_run2',remaining(.92),beta,eps=6e-5)
    le=v['lambda_eff']
    if le>46.994:beta*=1.38
    elif le<46.965:beta*=.63
    elif le<46.981:beta*=.83
    fit(p,u,w,name+'_finish',remaining(1.),[(1.,beta,6e-5,155)],interval=45)
    flush()
    log('deep_end',shape=list(shape),wall=clock()-start_time)
def main():
    p=Problem()
    for arg in sys.argv[1:]:
        *shape,seconds=map(int,arg.split('_'))
        deep(p,tuple(shape),seconds)
if __name__=='__main__':
    start()
    try:main()
    finally:finish()

