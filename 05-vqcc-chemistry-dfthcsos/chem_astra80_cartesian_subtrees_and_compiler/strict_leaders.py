# SPDX-License-Identifier: Apache-2.0
from measure import strict
from leaders import compile_leader_38
from trace80 import *
if __name__=='__main__':
    z,m,q,e,w,o,y=strict()
    rows=[]
    for k in range(4):
        for seed in [77,6174,80,81]:
            try:
                ops,s=compile_leader_38(y,k,m['gauge'],d_target_list=[18,16,14,12],seed=seed,n_threads=1)
                break
            except (AssertionError,ValueError) as err:print(k,seed,repr(err),flush=True)
        else:raise ValueError(k)
        post=y[:,k*5:k*5+5];prev=y[:,k*5-5:k*5] if k else np.zeros_like(post)
        r=record('strict38_'+str(k),ops,prev,post,dict(s,seed=seed,A=len(y),J=5,m=m['post_sign_m8'][k],L=7))
        print(r,flush=True);rows.append(r);save('results/strict_leaders.json',rows)
    check()
