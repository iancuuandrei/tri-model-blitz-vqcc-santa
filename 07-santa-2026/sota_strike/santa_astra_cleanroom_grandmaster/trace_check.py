"""Replay lineage from a trusted seed and fresh constructors. No public programs are read."""
from certify import *
from collections import Counter,defaultdict
import re
def parse_rows(file):
    with open(file,encoding='ascii') as f:
        for l in f:
            yield l.strip().split()
def check_blocks(file,source,kind):
    rows=iter(parse_rows(file))
    counts=Counter()
    for header in rows:
        i=header[0 if kind=='c' else 1]
        s,t,l,n=cases[i];k=int(header[-1 if kind!='c' else 5])
        if kind=='p':assert header==['P',i,*map(str,[len(s),*s,len(t),*t,l,n,k])]
        if kind=='j':assert header[0]=='J' and len(header)==5
        if kind=='c':assert header==[i,*map(str,[l,n,len(s),len(t),k,*s,*t])]
        p=[]
        for _ in range(k):
            op,a,b,d=next(rows)
            p.append([op,int(a),int(b),int(d)])
        if kind=='c':assert list(map(list,replay(i,source[i])))==p
        elif file=='fresh.jobs':assert p==source[i][counts[i]]
        else:assert p==source[i]
        counts[i]+=1
    assert counts and max(counts.values())== (2 if file=='fresh.jobs' else 1)
    return sum(counts.values())
def check():
    if not __debug__:raise ValueError('Run without -O')
    state=json.loads(Path('lineage.json').read_text())
    assert all(sha(p)==v for p,v in state['artifacts'].items())
    assert sha(FINAL+'.csv')==state['sha256']
    info=dict(input_hash=sha(official),trusted_seed_hash=sha(seedfile),puzzle_inputs=0,artifacts=len(state['artifacts']),blocks={},admitted={},replayed={})
    ids=[]
    for header in parse_rows('fresh.puzzles'):
        i=header[0];ids.append(i)
        s,t,l,n=cases[i]
        assert header==[i,*map(str,[l,len(s),len(t),*s,*t])]
    assert ids==[i for i in gap if gap[i]>0];info['puzzle_inputs']=len(ids)
    old={i:digest(p) for i,p in seed.items()}
    known=defaultdict(set);fresh=defaultdict(list)
    for src in state['sequence']:
        num=0
        for path in artifacts(src):
            for i,p,method in records(path):
                replay(i,p);known[(i,digest(p))].add(src);num+=1
                if src=='fresh':fresh[i].append(p)
        info['replayed'][src]=num
    assert set(fresh)==set(ids[:128]) and all(len(a)==2 for a in fresh.values())
    def verify_checkpoint(label,inputs):
        dat=programs(Path(label+'.csv'))
        origins={i:'seed' for i in seed}
        prev=old.copy()
        for r in reader(label+'_admissions.csv'):
            i=r['id'];src=r['source'];h=r['program_sha256']
            assert src in inputs and src in known[(i,h)] and int(r['after'])<int(r['before'])
            assert origins[i]==r['previous_source']
            origins[i]=src;prev[i]=h
        for i,p in dat.items():
            assert digest(p)==prev[i] and len(p)<=len(seed[i])
            replay(i,p)
        info['admitted'][label]={'rows':len(dat),'score':sum(map(len,dat.values())),'sha256':sha(label+'.csv'),'unchanged_seed':sum(x=='seed' for x in origins.values())}
        return dat
    def ck(file,src):
        kind={'jobs':'j','cases':'c','pfmt':'p'}[file.rsplit('.',1)[1]]
        info['blocks'][file]=check_blocks(file,src,kind)
    for file in ('seed.jobs','seed.pfmt','seed.cases'):ck(file,seed)
    assert check_blocks('fresh.jobs',fresh,'j')==256
    info['blocks']['fresh.jobs']=256
    A=verify_checkpoint('a',['press','wins','cool','tri'])
    for file in ('a.jobs','a.pfmt','a.cases','dense.jobs','large.jobs','tight.jobs','heat.jobs'):ck(file,A)
    allow=['press','wins','cool','tri','fresh','cold','cpu1','tight','hot','bridges']
    B0=verify_checkpoint('b',allow);ck('b.jobs',B0)
    D0=verify_checkpoint('d',allow);ck('d.cases',D0)
    allow.extend(['mid','cuda2','release'])
    for plan in sorted(Path().glob('epoch*_plan.json'),key=lambda p:int(p.stem[5:].split('_')[0])):
        x=json.loads(plan.read_text())
        if not set(x['shards']).issubset(state['sequence']):continue
        parent=state['sequence'][:state['sequence'].index(x['shards'][0])]
        before=seed.copy()
        for name in parent:
            for file in artifacts(name):
                for i,p,m in records(file):
                    if len(p)<len(before[i]):before[i]=p
        # The checked input is the strict per-ID minimum of completed prior rounds.
        emitted=D/'tmp'/('pre_'+plan.stem+'.csv');emit(emitted,before)
        assert sha(emitted)==x['base']
        for shard in x['shards']:ck(shard+'.jobs',before)
        allow.extend(x['shards'])
    if 'project' in state['sequence']:
        cfg=json.loads(Path('project_plan.json').read_text())
        assert set(cfg['predecessors']).issubset(allow)
        assert sha('pre_project.csv')==cfg['input_sha256']
        prev0=verify_checkpoint('pre_project',cfg['predecessors'])
        ck('project.cases',prev0)
        allow.append('project')
    final=verify_checkpoint(FINAL,allow)
    assert set(state['sequence']).issubset(allow)
    # A shorter R record must never be overlooked by the merge.
    for src in state['sequence']:
        for file in artifacts(src):
            for i,p,m in records(file):assert len(final[i])<=len(p)
    info['status']='PASS'
    info['scope']='Every input block compared with official fields and allowed predecessor. Every candidate considered by merge replayed. Each winner traced to seed or admitted artifact and no shorter R record left behind.'
    Path('trace_check.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    print(info['status'],len(final),'rows',sum(info['replayed'].values()),'candidate replays',sum(info['blocks'].values()),'input blocks')
if __name__=='__main__':check()