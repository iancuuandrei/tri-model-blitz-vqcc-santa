from admit import *
from polish import processed
import statistics,re
def bucket(source):
    if source=='seed':return 'seed'
    if source.startswith('donors/'):
        f=json.loads(Path(source).with_suffix('.json').read_text())['file']
        return Path(f).relative_to(w.parent).parts[0]
    if source.startswith('santa_neon'):return source.split('/')[0]
    return re.sub(r'[0-9]+$','',Path(source).stem)
def metrics():
    pr,src,hist,rev=restore()
    info=status(pr);seen=processed();won=[i for i in rank if len(pr[i])<len(seed[i])]
    todo=[i for i in won if (i,digest(pr[i])) not in seen]
    info.update(sha256=sha(FINAL),seed_sha256=sha(seedfile),puzzle_sha256=sha(puzzles),verifier_sha256=sha(verifier),verified_checkpoints=rev,
                 ledger_entries=len(hist),public_numeric_score=sum(target.values()),initial_gap=sum(gap.values()),top200_initial_gap=sum(gap[i] for i in top),unpolished=len(todo))
    table('admissions.csv',' '.join(hist[0]),([e[c] for c in hist[0]] for e in hist))
    def row(i):
        return [i,len(seed[i]),len(pr[i]),len(seed[i])-len(pr[i]),target[i],len(pr[i])-target[i],int(i in top),bucket(src.get(i,'seed')),digest(pr[i])]
    columns='id seed final saved public_numeric remaining top200 source program_sha256'
    gains=sorted(won,key=lambda i:(len(pr[i])-len(seed[i]),-gap[i],i))
    table('top25.csv',columns,(row(i) for i in gains[:25]))
    table('results.csv',columns,(row(i) for i in rank))
    table('remaining.csv',columns,(row(i) for i in sorted(rank,key=lambda i:(target[i]-len(pr[i]),i))))
    table('beats_and_ties.csv',columns,(row(i) for i in rank if len(pr[i])<=target[i]))
    table('stage_b_pending.csv',columns,(row(i) for i in todo))
    bins=[]
    for lo,hi in [(0,99),(100,149),(150,199),(200,249),(250,399)]:
        ids=[i for i in rank if lo<=len(seed[i])<=hi]
        initial=sum(len(seed[i]) for i in ids);end=sum(len(pr[i]) for i in ids);bench=sum(target[i] for i in ids)
        bins.append([lo,hi,len(ids),initial,end,initial-end,initial-bench,end-bench,len(set(ids)&set(won))])
    table('size_groups.csv','min max rows seed final saved original_gap final_gap improved',bins)
    info['large_initial_gap']=sum(v[6] for v in bins[2:])
    info['large_remaining_gap']=sum(v[7] for v in bins[2:])
    progress=[]
    for k in range(1,rev+1):
        obj=json.loads(Path(f'checkpoints/{k:04}/receipt.json').read_text())
        progress.append([k,*[obj[c] for c in ('score','saved','improved','top200_saved','beat','tied','sha256')]])
    table('checkpoints.csv','revision score saved improved top200_saved beat tied sha256',progress)
    stats=[]
    for name in sorted(set(bucket(e['source']) for e in hist)):
        events=[e for e in hist if bucket(e['source'])==name]
        stats.append([name,len(events),len({e['id'] for e in events}),sum(e['saved'] for e in events),sum(bucket(s)==name for s in src.values())])
    table('sources.csv','source admissions unique_rows marginal_saved last_source_rows',stats)
    assert sum(t[3] for t in stats)==info['saved']
    # Pilot times are requested cooling budgets, not the much longer wall times
    # consumed by the stock fallback scheduler. The custom engines report CPU.
    timed=[];gc=[];splits=collections.Counter();deep=set();horizons=[]
    for f in [Path('deep0.log'),Path('deep1.log')]:
        for line in f.read_text().splitlines():
            if line.startswith('CFG '):
                s=line.split()
                i=s[3];gc.append((i,s[1],int(s[5]),int(s[7]),int(s[14])))
                timed.append([i,'gcg',60,1]);deep.add(i)
    for name in ('hyper','tri'):
        for line in Path(name+'.log').read_text().splitlines():
            if line.startswith('scored_'):
                i=line.split()[0];deep.add(i);timed.append([i,name,60,1])
    table('stock_cooling.csv','id config start end unallocated',gc)
    for path in sorted(Path().glob('*.log')):
        if not path.stem.startswith(('horizon','warm','window','side','pioneer','extra','rescue','focus','tail','broad')):continue
        for line in path.read_text().splitlines():
            if not line.startswith('F scored_'):continue
            s=line.split();i=s[1]
            t=float(s[15]);timed.append([i,path.stem,t,int(i in top)])
            if float(s[13])>=60:deep.add(i)
            horizons.append([path.stem,*s[1:16]])
    table('walks.csv','batch id start end raw_min mixed_min sampled_peak probes warm_wins beam_wins cold_wins snapshots min_failed_excess cooling_cpu inspection_cpu total_cpu',horizons)
    for path in sorted(Path().glob('polish*.receipt.json')):
        r=json.loads(path.read_text())
        for i,v in r['cuda'].items():
            splits['rows']+=1;splits['cones']+=v['cones'];splits['five_step']+=v['five_step'];splits['saved']+=v['saved']
            timed.append([i,'cuda',v['elapsed'],int(i in top)])
        for stage in ['dual','rebuild']:
            f=Path(path.name.split('.')[0])/(stage+'.raw')
            for line in f.read_text().splitlines():
                if line.startswith('O '):
                    v=line.split()
                    timed.append([v[1],stage,float(v[-1]),int(v[1] in top)])
        splits['batches']+=1
        splits['reverse_rows']+=len(r['steps'][-1]['hashes'])
        for win in r['wins']:splits['gain_'+win['method']]+=win['before']-win['after']
    table('timing.csv','id engine seconds top200',timed)
    measured=sum(t for i,m,t,flag in timed)
    focused=sum(t for i,m,t,flag in timed if flag)
    info.update(deep_top200=len(deep.intersection(top)),untimed_top200=sorted(set(top)-deep),stage_b=dict(splits),
                timed_search_seconds=round(measured,3),timed_top200_seconds=round(focused,3),timed_top200_fraction=round(focused/measured,6),
                timing_method='Stock GC and SNIPER use their 60 s requests, custom walks include CPU and inspection, CUDA uses elapsed per case, dual and rebuild use elapsed printed by engines. Excludes untimed scheduler fallback, reversing, verification, orchestration, compilation and setup.')
    info['strict_gates']={str(x):max(0,info['score']-x+1) for x in (132000,130000,128000,125000)}
    Path('metrics.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps({k:v for k,v in info.items() if k not in ('untimed_top200','timing_method')}))
    return info
if __name__=='__main__':metrics()
