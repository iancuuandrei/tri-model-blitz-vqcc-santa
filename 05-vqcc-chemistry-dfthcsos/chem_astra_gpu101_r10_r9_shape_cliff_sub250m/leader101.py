# SPDX-License-Identifier: Apache-2.0
"""Variable 3+8 high-domain leader. Include every legal low of the partial high bank."""
from receipt92 import *
from schedule96 import *
def fit_leader(q,k,profile='fast',debug=False):
    x,y=col.ends(q,k)
    H=(len(q)+7)//8
    base=14 if k else 9
    best=None;tried=[]
    fronts=[[77,24,2,18],[177,16,2,16],[77,8,1,14]]
    if profile=='tuned':fronts.insert(0,[77,96,6,18])
    for front in fronts:
        try:
            p=planes(q,k,front);break
        except (ValueError,AssertionError):continue
    else:raise ValueError('plane decomposition')
    n=(2*len(p[0])+base-H+1)//2
    from itertools import combinations
    gauges=controls(len(q)) if k else []
    public=[(1<<H)-1]+[col.pack((np.arange(H)>>b)&1) for b in range(8)]+gauges
    available=len(leader._span(public+[a&b for a,b in combinations(public,2)]))-base
    cap=base+78
    pool=min(available,36 if k else 27,max(12,cap-2*n-2-base))
    assert pool>0
    # Calibration uses rank of the full high space and predicted dimension of the suffix.
    # No sample table contributes words or costs to the promoted proofs.
    n0=n-2
    opts=[(94,n0,2 if k else 7),(189,n-1 if k else n-3,2 if k else 7),
          (394,n if k else n-2,2 if k else 7),(294,n-3,2 if k else 7)]
    if profile=='quick':opts=[(94,n-1 if k else n-3,2 if k else 7)]+opts
    if profile=='tuned':opts=opts[1:]+opts[:1]
    if profile in ('focus189','focus394'):
        v=int(profile[5:])
        opts=[item for item in opts if item[0]==v]
    for seed,lock,anc in opts:
        start=cap-2*lock
        if profile=='quick':start=(H-2*lock)//2-7
        cut=lock+ (7 if k else 3)
        limit={'quick':125000,'fast':880000,'tuned':4800000,'focus189':23000000,'focus394':33000000}[profile]
        opts1=dict(sched_seed=seed,n_threads=1,n_pref_lock=lock,n_keep_anc_override=anc,prefix_start=max(base+pool,start),budget=limit,pool=pool,cut=cut)
        try:
            op,st=cache89.compile_leader_38(q,k,controls(len(q)),pairs_cached=p,verify=False,debug=debug,**opts1)
            assert sym85.verify_trace(op,x,y)['ccx']==st['ccx']
        except (AssertionError,ValueError,StopIteration,IndexError) as exc:
            if debug:
                import traceback
                traceback.print_exc()
            tried.append((opts1,repr(exc)));continue
        tried.append((opts1,st['ccx']))
        if best is None or st['ccx']<best[1]['ccx']:best=op,st,opts1
        if profile in ('quick','fast','tuned') or st['hi']<=H-base+1:break
    if best is None:raise ValueError(tried)
    op,st,opts1=best
    return op,dict(method='leader38',front=front,H8=H,opts=opts1,tried=tried,W=st['W'],hi=st['hi'],lo=st['lo'],stalls=st['stalls'])
if __name__=='__main__':
    checkenv()
    from physics import angles,words
    from orientation import frame,planted_shift
    for rank in [9,10]:
        z=states.read(HERE/f'runs/start{rank}')
        e=z['edges']
        q=frame(words(angles(np.vstack([np.eye(76),z['u']]),e)),e,planted_shift(76+len(z['u'])))[0]
        for k in (3,0):
            t=time.perf_counter()
            try:
                ops,r=fit_leader(q,k,debug=True)
                x,y=col.ends(q,k)
                print('TEST',rank,k,time.perf_counter()-t,r,sym85.verify_trace(ops,x,y),sym87.replay(ops,[sym87.packed(z) for z in x],[sym87.packed(z) for z in y]),flush=True)
            except Exception:
                import traceback
                traceback.print_exc()
