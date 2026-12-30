# Astra 95: schedule functions only.
# SPDX-License-Identifier: Apache-2.0
"""Astra 94. Symbolic leader/retained control synthesis, no binary serialization."""
from compile94 import *
import leader,cache89
from orientation import controls,frame
def planes(q,k,opts):
    seed,beam,rep,dt=opts[:4]
    x,y=col.ends(q,k)
    return leader.solve_m8_paired_planes(col.dbits(x^y),[],[dt],seed+7919*k,1,beam,rep)
def leaderemit(q,k,p,opt,hop=None):
    if len(opt)==8:
        seed,n,anc,slack=opt[4:]
        return leader.compile_leader_38(q,k,controls(len(q)),sched_seed=seed,n_threads=1,n_pref_lock=n,n_keep_anc_override=anc,lock_slack=slack,pairs_cached=p,verify=False)
    seed,n,anc,start,lim,pool,cut=opt[4:]
    return cache89.compile_leader_38(q,k,controls(len(q)),sched_seed=seed,n_threads=1,n_pref_lock=n,n_keep_anc_override=anc,prefix_start=start,budget=lim,pairs_cached=p,verify=False,pool=pool,cut=cut,hop=hop)
def reemit(q,k,row):
    x,y=col.ends(q,k)
    opt=row['opts']
    if row['m']==30:
        return leaderemit(q,k,planes(q,k,opt),opt,row.get('hop'))
    pp=f.joint(x,y,opt)
    return f.assemble(x,y,pp,k,opt[-1],True)
