# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual A100 co-training path on the passing job_04db control."""
from campaign164 import *
from types import SimpleNamespace
start135()
try:
    args=SimpleNamespace(beta=2.5e-7,relock_stages=38,relock_steps=56,fit_iters=240)
    p=Problem()
    with evaluator() as check:
        path=ROOT/'inputs/old12_111_33.npz'
        seed=check(path)
        assert seed['chemistry_pass']
        for m in (24,23):
            tag=f'control12_m{m}'
            if (ROOT/'receipts'/(tag+'.selection.json')).is_file():continue
            log('follower_control',seed=seed['sha256'],m=m,params=vars(args))
            rec=follow(p,path,tag,m,check,args)
            log('follower_result',m=m,selected=rec['name'],passed=rec['chemistry_pass'],**stats())
            flush()
    del p
finally:release135('control12')

