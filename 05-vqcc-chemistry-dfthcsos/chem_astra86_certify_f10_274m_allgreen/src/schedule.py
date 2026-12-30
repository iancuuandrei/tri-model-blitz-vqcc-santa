# SPDX-License-Identifier: Apache-2.0
"""Re-solve each decomposition. Only discrete compiler settings persist."""
import leader
import follower
from table import GAUGE, dbits, ends

# k -> (schedule seed, prefix locks, retained anchors, lock slack)
LEADERS={0:(377,13,8,21),1:(77,13,2,21),2:(77,13,2,21),3:(177,13,2,21),9:(77,13,2,21)}
# k -> (last-plane trial, index of delayed monomial, high schedule seed)
FOLLOWERS={4:(0,4,84),5:(0,1,86),6:(0,2,86),7:(1,4,85),8:(4,1,84),
           10:(3,1,84),11:(1,0,84),12:(0,4,84),13:(2,4,87),14:(6,0,85)}

def solve(words,k):
    x,y=ends(words,k)
    if k in LEADERS:
        return leader.solve_m8_paired_planes(dbits(x^y),[],[18],77+7919*k,1)
    trial,late,_=FOLLOWERS[k]
    return follower.joint(x,y,trial,late)

def emit(words,k,solved,settings=None):
    if k in LEADERS:
        seed,lock,anc,slack=settings or LEADERS[k]
        return leader.compile_leader_38(words,k,GAUGE,pairs_cached=solved,seed=77,
               sched_seed=seed,n_threads=1,n_pref_lock=lock,n_keep_anc_override=anc,
               lock_slack=slack,verify=False)
    _,_,seed=settings or FOLLOWERS[k]
    return follower.assemble(*ends(words,k),solved,k,seed,"toggle",label="late_fifth")
