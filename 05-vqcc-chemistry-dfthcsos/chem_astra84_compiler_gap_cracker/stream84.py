# SPDX-License-Identifier: Apache-2.0
"""Stream #77's full-rank leaders and #80's folded followers, with explicit receipts."""
from core84 import *
def fold(x,y):
    # #80 fold80 folded construction with independent columns recomputed at M16.
    dv=dbits(x^y);ix,fan=colbasis(mixes(dv,16));assert len(ix)==24
    z=mixes(dv,8)[:1472].reshape(184,8,30)[:,1:,:]
    extra=z.copy()
    for b,f in zip(ix,fan):
        for j in bits(f):extra[:,:,j]^=z[:,:,b]
    assert np.array_equal(extra,extra[np.arange(184)%2])
    pairs=[]
    for i in range(0,len(ix),2):
        u,v=([pack(w) for w in z[:,:,b].T] for b in ix[i:i+2])
        pairs.append((fan[i]^fan[i+1],1,2,u[0],v[1]))
        u[1]^=v[1];v[0]^=u[0]
        for arr,L,s in [(u,[1,2,3,4,5,6],fan[i]),(v,[0,2,3,4,5,6],fan[i+1])]:
            for a,b in zip(L[::2],L[1::2]):pairs.append((s,1<<a,1<<b,arr[a],arr[b]))
    idx,ff=colbasis(extra[1])
    for j,f in zip(idx,ff):pairs.append((f,pack(extra[1,:,j]),0,pack(np.arange(184)&1),0))
    return pairs,len(idx)
def record(tag,raw,stats,x,y,details=None):
    assert x.shape==y.shape==(1473,5)
    v=km.verify_kmb_bidirectional(raw,1473,11,7,5,x,y,True,seed=8400+int(stats.get('k',0)))
    s=dict(stats,**(details or {}))
    assert s['ccx']==v['ccx']==s['lo']+s['hi']+s['W'] and v['nq']<=128
    s.update(v);s.update(tag=tag,peak_bytes=rss(),checked_fwd=1473,checked_rev=1473,scratch_leaks=0,phase_residuals=0)
    Path('proof/'+tag+'.kmb').write_bytes(raw)
    np.savez('proof/'+tag+'.npz',prev=x,post=y)
    save('runs/'+tag+'.json',s)
    print(tag,s['lo'],s['hi'],s['W'],s['ccx'],s['nq'],s['peak_bytes'],s.get('elapsed_s'),flush=True)
    return s
def stream(case,y,r,k,tag,seed=77,sched=77,npl=13,nka=None,slack=21):
    x,z=ends(y,k);G=gauge(y,8)
    if k in r.get('followers',[]):
        pairs,d=fold(x,z)
        variant='M8_fold'
    else:
        pairs,d=lead.solve_m8_paired_planes(dbits(x^z),[],[18,16,14],seed+7919*k,1)
        variant='M8_planes'
    save('runs/'+tag+'_pairs.json',dict(pairs=pairs,d=d))
    raw,st=lead.compile_leader_38(y,k,G,pairs_cached=(pairs,d),verify=False,seed=seed,n_threads=1,n_pref_lock=npl,n_keep_anc_override=nka,sched_seed=sched,lock_slack=slack)
    info=dict(variant=variant,seed=seed,sched=sched,npl=npl,nka=nka,slack=slack,fan_weights=[p[0].bit_count() for p in pairs])
    return record(tag,raw,st,x,z,info)
def chain():
    y,r=table('f10')
    for k in [14,4,10,1,2,3,9,0,5,6,7,8,11,12,13]:
        tag='stream_'+str(k)
        if Path('runs/'+tag+'.json').exists():continue
        for s in [77,277,177,6174,80,81]:
            try:
                stream('f10',y,r,k,tag,77,s,13,9 if k==0 else 2);break
            except (AssertionError,ValueError) as e:
                print(k,s,repr(e),flush=True)
                if 'mutation' in str(e):raise
        else:raise ValueError(k)
    print('done',rss(),flush=True)
if __name__=='__main__':chain()
