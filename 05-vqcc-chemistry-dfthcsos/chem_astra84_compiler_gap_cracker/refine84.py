from stream84 import *
def refine(rounds):
    y,r=table('f10')
    for j in range(rounds):
        for k in [3,0,6,14,7,8,13,5,4,10,11,12,1,2,9]:
            d=read(f'runs/stream_{k}_pairs.json')
            old=read(f'runs/stream_{k}.json')
            smin=min([old['hi']]+[read(f)['hi'] for f in Path('runs').glob(f'better_{k}_*.json')])
            target=183 if not k else 171 if k in r['followers'] else 172
            if smin<=target:continue
            if k not in r['followers'] and k!=3 and j<1:continue
            seed=277+100*j;n=12+j%4;na=([9,8,10][j%3] if k==0 else [2,2,1][j%3])
            try:
                raw,st=lead.compile_leader_38(y,k,r['gauge'],pairs_cached=(d['pairs'],d['d']),verify=False,n_threads=1,n_pref_lock=n,n_keep_anc_override=na,sched_seed=seed,lock_slack=21)
            except (AssertionError,ValueError) as err:print(k,seed,repr(err),flush=True);continue
            print(k,seed,st['hi'],smin,flush=True)
            if st['hi']<smin:
                info=dict(variant=old['variant'],seed=77,sched=seed,npl=n,nka=na,slack=21,fan_weights=old['fan_weights'])
                record(f'better_{k}_{seed}',raw,st,*ends(y,k),info)
    print('peak',rss())
if __name__=='__main__':refine(int(sys.argv[1]))
