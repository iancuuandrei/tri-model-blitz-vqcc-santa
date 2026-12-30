# SPDX-License-Identifier: Apache-2.0
"""Calibrate prefix search on short-probe words, separately from any promotion."""
from leader101 import *
from orientation import planted_shift
def calibration():
    checkenv()
    p=HERE/'runs/probe10_T167_archived'
    assert digest(p/'grid.npz')==json.loads((p/'cpu.json').read_text())['rows'][-1]['grid_sha256']
    with np.load(p/'grid.npz') as z:q=np.vstack([planted_shift(76),z['q']])
    out=[]
    for k in (3,0):
        x,y=col.ends(q,k)
        for dt in (20,18):
            start=time.monotonic()
            try:pre=planes(q,k,[77,96 if dt==20 else 24,2,dt])
            except (AssertionError,ValueError):
                print(k,dt,'No plane decomposition',time.monotonic()-start,flush=True)
                continue
            print(k,dt,len(pre[0]),time.monotonic()-start,flush=True)
            H=(len(q)+7)//8;base=14 if k else 9
            n=(2*len(pre[0])+base-H+1)//2
            for seed,lock,limit in [(94,n-2,900000),(189,n-1 if k else n-3,5500000),(394,n if k else n-2,14900000)]:
                t=time.monotonic()
                st=base+78-2*lock
                opt=dict(sched_seed=seed,n_threads=1,n_pref_lock=lock,n_keep_anc_override=2 if k else 7,prefix_start=st,budget=limit,pool=36 if k else 27,cut=lock+(7 if k else 3))
                try:
                    op,m=cache89.compile_leader_38(q,k,controls(len(q)),pairs_cached=pre,verify=False,**opt)
                    a=sym85.verify_trace(op,x,y)
                    b=sym87.replay(op,[sym87.packed(z) for z in x],[sym87.packed(z) for z in y])
                    assert a['ccx']==m['ccx']==b['ccx'] and not any(b['errors'].values())
                    r=dict(k=k,dt=dt,opts=opt,elapsed=time.monotonic()-t,ccx=m['ccx'],over=m['hi']-H+base,stalls=m['stalls'],prefix_hits=len(m['locks']),first=min(map(int,m['locks']),default=None),process=cpu_info())
                    print(k,dt,seed,lock,st,r['ccx'],r['over'],r['prefix_hits'],r['first'],r['elapsed'],flush=True)
                    out.append(r)
                    savejson(HERE/'calibration101.json',out)
                except (AssertionError,ValueError,TypeError,StopIteration) as err:print(k,seed,repr(err),flush=True)
            break
if __name__=='__main__':calibration()
