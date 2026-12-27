"""Reproduce the exact admitted CSV and audit, with no search and no network calls."""
import csv, json, statistics, sys
from pathlib import Path
from admit import *
FINAL='submission_cleanroom_astra'
GATES=(128000,123788,121000,120000)
def artifacts(src):
    if src in ('press','release','repair','unlock'): return sorted(Path().glob(src+'_scored_*.win'))
    if src=='wins':return sorted(Path('wins').glob('scored_*.json'))
    if src.startswith(('cpu','cuda')): return sorted((Path(src)/'wins').glob('scored_*.json'))
    return [Path(src+'.raw')]
def stats(progs,seq):
    totals=comparisons(progs)
    a={r['id']:r for r in reader(FINAL+'_lengths.csv')}
    assert len(a)==1000 and set(a)==set(cases)
    h=list(reader(FINAL+'_admissions.csv'))
    history={i:len(seed[i]) for i in cases}
    active={i:'seed' for i in cases}
    for r in h:
        i=r['id']
        assert r['previous_source']==active[i] and int(r['before'])==history[i] and int(r['after'])<history[i]
        history[i]=int(r['after']);active[i]=r['source']
    for i,p in progs.items():
        assert history[i]==len(p)<=len(seed[i]) and active[i]==a[i]['source'] and digest(p)==a[i]['program_sha256']
        assert replay(i,p) or set(cases[i][1]).issubset(cases[i][0])
    assert len(progs)==totals['beat']+totals['tied']+totals['behind']==1000
    assert totals['score']==123788+totals['gap'] and totals['saved']==sum(int(r['saved']) for r in h)
    audit=json.loads(Path('final_audit.json').read_text())
    assert audit['sha256']==sha(FINAL+'.csv') and audit['operations']==totals['score']
    assert all(v['any_id']==0 for v in audit['references'].values())
    stats={**totals,'worse_than_seed':sum(len(progs[i])>len(seed[i]) for i in progs),'sha256':audit['sha256'],
           'verified_errors':0,'puzzles_sha256':sha(official),'seed_sha256':sha(seedfile),'verifier_sha256':sha(BINARY),
           'reference_comparisons':audit['references'],'initial_gap':sum(gap.values()),'seed_score':142558,'reference_length':123788,
           'strict_gates':{str(x):dict(passed=totals['score']<x,additional_ops_needed=max(0,totals['score']-x+1)) for x in GATES},
           'solver_workers_max':3,'target_count':sum(len(c[1]) for c in cases.values()),
           'max_used_register':max(max(u[1:]) for p in progs.values() for u in p),'max_ops':max(map(len,progs.values()))}
    stats['marginal_by_source']={}
    for s in seq:
        selected=[r for r in h if r['source']==s]
        stats['marginal_by_source'][s]={'admissions':len(selected),'operations_saved':sum(int(r['saved']) for r in selected),'retained':sum(v==s for v in active.values())}
    stats['retained_seed']=sum(v=='seed' for v in active.values())
    stats['gpu']={}
    for stem in ('cuda1','cuda2','cpu1'):
        f=Path(stem+'.log')
        if not f.exists():continue
        lines=f.read_text().splitlines()
        gpu=stem.startswith('cuda')
        entries=[r.split() for r in lines if r.startswith('GPU ' if gpu else 'CPU ')]
        if not entries:continue
        if not gpu:stats['cpu_avx512']={}
        stats['gpu' if gpu else 'cpu_avx512'][stem]=dict(rows=len(entries),examined_cones=sum(int(r[3]) for r in entries),
              five_step_cones=sum(int(r[4]) for r in entries) if gpu else None,
              raw_saved=sum(int(r[-2]) for r in entries),beam128_attempts=sum(r.startswith('BEAM ') and r.split()[3]=='128' for r in lines))
    stats['runs']={}
    for stem in ('cool','tri','press','hot','tight','bridges','cold','mid','release','reanneal','late','finish'):
        f=Path(stem+'.log')
        if not f.exists(): continue
        lines=[l.split() for l in f.read_text().splitlines() if l.startswith('scored_')]
        if stem=='tri': lines=[l.split() for l in f.read_text().splitlines() if 'prog ' in l]
        record={'rows':len(lines)}
        if stem in ['cool','hot','tight','cold','mid','late','finish','reanneal']:
            record['raw_saved_against_input']=sum(int(r[1])-int(r[3]) for r in lines)
            record['schedulable_saved_against_input']=sum(int(r[1])-int(r[2]) for r in lines)
        if stem=='bridges':
            record.update(pair_probes=sum(int(r[3]) for r in lines),accepted_moves=sum(int(r[4]) for r in lines),direct_pair_move_savings=sum(int(r[5]) for r in lines))
        stats['runs'][stem]=record
    if 'project' in seq:
        sub=[r.split() for r in Path('project.log').read_text().splitlines()]
        stats['runs']['project']=dict(rows=len(sub),**{name:sum(int(r[col]) for r in sub) for col,name in enumerate(('trials','shorter_value_sets','potential_savings_over_trials','probes','beam128','beam_success','full_savings','partial_savings'),3)})
    stats['fresh']=dict(rows=len(list(reader('fresh_lengths.csv'))),structured=128,randomized=128)
    Path('result.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    with open('per_size.csv','w',encoding='utf8',newline='') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(['min_seed','max_seed','rows','seed','numeric_target','output','saved','gap','improved','strict_wins'])
        for lo,hi in [(0,49),(50,99),(100,149),(150,199),(200,249),(250,399)]:
            keys=[i for i in cases if lo<=len(seed[i])<=hi]
            s=sum(len(seed[i]) for i in keys);t=sum(target[i] for i in keys);o=sum(len(progs[i]) for i in keys)
            out.writerow([lo,hi,len(keys),s,t,o,s-o,o-t,sum(len(progs[i])<len(seed[i]) for i in keys),sum(len(progs[i])<target[i] for i in keys)])
    with open('strict_wins.csv','w',encoding='utf8',newline='') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(['id','length','numeric_target','advantage'])
        for i in cases:
            if len(progs[i])<target[i]:out.writerow([i,len(progs[i]),target[i],target[i]-len(progs[i])])
    print('Gates',stats['strict_gates'])
def assemble(seq,expected):
    assert __debug__ and len(seq)==len(set(seq))
    files={str(p):sha(p) for s in seq for p in artifacts(s)}
    if expected is not None:assert files==expected['artifacts'],'changed search artifacts'
    best=merge(seq,FINAL,True)
    assert programs(Path(FINAL+'.csv'))==best
    obj=dict(sequence=seq,artifacts=files,sha256=sha(FINAL+'.csv'))
    if expected is not None:assert expected==obj
    stats(best,seq)
    Path('lineage.json').write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Do not pass -O')
    if len(sys.argv)>1:assemble(sys.argv[1:],None)
    else:
        expected=json.loads(Path('lineage.json').read_text())
        assemble(expected['sequence'],expected)