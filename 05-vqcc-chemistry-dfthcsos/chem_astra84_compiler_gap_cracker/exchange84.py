# SPDX-License-Identifier: Apache-2.0
from stream84 import *
def exchange(c,k,seed,cut,keep,slack=18):
    y,r=table(c);G=gauge(y,8)
    if c=='77':
        x,z=ends(y,k)
        fn=Path(f'runs/source77_{k}_pairs.json')
        if not fn.exists():
            ps,d=lead.solve_m8_paired_planes(dbits(x^z),[],[18,16],77+7919*k,1)
            save(fn,dict(pairs=ps,d=d))
        data=read(fn)
    else:data=read(f'runs/stream_{k}_pairs.json')
    tag=f'ex_{c}_{k}_{cut}_{seed}'
    if Path('runs/'+tag+'.json').exists():return read('runs/'+tag+'.json')
    try:
        raw,st=lead.compile_leader_38(y,k,G,pairs_cached=(data['pairs'],data['d']),seed=77,sched_seed=seed,n_threads=1,n_pref_lock=cut,lock_slack=slack,n_keep_anc_override=keep,verify=False)
    except (ValueError,AssertionError) as e:
        print(tag,repr(e),flush=True);return {}
    print(tag,st['hi'],st['hi_min_exact'],st['n_extra_185'],st['n_term'],flush=True)
    stats=dict(variant='M8_fold' if k in r.get('followers',[]) else 'M8_planes',seed=77,sched=seed,npl=cut,nka=keep,slack=slack,fan_weights=[p[0].bit_count() for p in data['pairs']])
    return record(tag,raw,st,*ends(y,k),stats)
if __name__=='__main__':
    for c,k in [('f10',14),('77',1),('f10',3),('f10',7),('f10',8),('f10',13),('f10',1),('f10',2),('f10',9)]:
        exchange(c,k,84,7 if k>=4 and k!=9 else 10,2,20 if k in [1,2,3,9] else 16)
    print(rss())
