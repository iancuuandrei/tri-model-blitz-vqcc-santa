"""Independently replay only the accepted rows and check the recorded search inputs."""
from admit import *
from functools import lru_cache
import io
def encoded(ids,pr,fmt,prefix='',rand=284601):
    buf=io.StringIO()
    for i in ids:
        p=pr[i];s,t,l,n=cases[i]
        trace=replay(i,p)
        if fmt=='cases':print(i,l,n,len(s),len(t),len(p),*s,*t,file=buf)
        elif fmt=='pfmt':print(prefix+'P',i,len(s),*s,len(t),*t,l,n,len(p),file=buf)
        elif fmt=='jobs':print('J',i,1,rand+7919*int(i[-4:]),len(p),file=buf)
        else:raise ValueError(fmt)
        for x in (trace if fmt=='cases' else p):print(*x,file=buf)
    return buf.getvalue()
def certify(preflight=False):
    best,src,hist,rev=restore()
    library={(i,digest(p)):p for i,p in seed.items()}
    for i,p in seed.items():replay(i,p);assert digest(p) not in excluded
    current=seed.copy()
    artifacts={}
    @lru_cache(maxsize=32)
    def evidence(path):
        f=Path(path)
        assert w in f.resolve().parents
        artifacts[path]=sha(f)
        indices={}
        for i,p,offset in record_stream(f):
            replay(i,p)
            indices[(i,digest(p))]=(p,offset)
        return indices
    donors={}
    for f in Path('donors').glob('*.json'):
        q=json.loads(f.read_text());h=q['sha256']
        assert f.stem==h and q['zero_overlap'] and q['rows']==1000 and 'VERIFIED puzzles=1000 ' in q['verified']
        assert all(t['any_id']==0 for t in q['references'].values())
        r=f.with_suffix('.raw').as_posix()
        assert sha(r)==q['raw_sha256']
        assert q['program_sha256']=={i:k for i,k in evidence(r)}
        donors[h]=q
    prev=0
    for e in hist:
        i=e['id'];h=e['program_sha256'];key=(i,h);f=e['source']
        assert e['revision']>=prev and e['revision']<=rev;prev=e['revision']
        assert len(current[i])==e['before'] and digest(current[i])==e['previous_sha256']
        if f.startswith('santa_neon_'):
            f,donor=f.rsplit('@',1)
            assert Path(donors[donor]['file']).relative_to(w.parent).as_posix()==f
            f='donors/'+donor+'.raw'
        if f.startswith('donors/'):assert Path(f).stem in donors
        p,pos=evidence(f)[key]
        assert pos==e['offset'] or (e['offset']==-1 and f.startswith('donors/'))
        assert e['after']==len(p)<e['before'] and e['saved']==e['before']-e['after'] and h not in excluded
        current[i]=p;library[key]=p
    if preflight:
        assert current==best
    else:
        assert current==best==programs(FINAL)
        emit('reproduced.csv',current)
        assert sha('reproduced.csv')==sha(FINAL)
    for num in range(1,rev+1):
        d=Path('checkpoints')/f'{num:04}'
        r=json.loads((d/'receipt.json').read_text())
        assert sha(d/'best.csv')==r['sha256'] and sha(d/'ledger.jsonl')==r['ledger_sha256']
        msg=(d/'verify.log').read_text()
        assert 'VERIFIED puzzles=1000 score='+str(r['score'])+' ' in msg and 'submission_sha256='+r['sha256'] in msg
    inputs=0;searches=0
    def validate(f,ids,pr):
        nonlocal inputs,searches
        f=Path(f);fmt=f.suffix[1:]
        actual=f.read_text()
        assert encoded(ids,pr,fmt)==actual,f
        inputs+=len(ids);searches+=1;artifacts[f.name]=sha(f)
    for k in range(2):validate(f'deep{k}.jobs',top[k:16:2],seed)
    validate('hyper.pfmt',top[16:19],seed)
    validate('tri.pfmt',top[19:22],seed)
    validate('warm.cases',top[:22]+top[96:106]+top[195:200],programs(Path('checkpoints/0001/best.csv')))
    for f in sorted(Path().glob('*.plan.json')):
        j=json.loads(f.read_text());ids=list(j['members'])
        if preflight and j.get('kind')=='polish' and not Path(j['name']+'.receipt.json').exists():continue
        if preflight and j.get('kind')!='polish' and not Path(j['name']+'.done').exists() and not Path(j['name']+'.interrupted.json').exists():continue
        section={i:library[i,j['members'][i]] for i in ids}
        if j.get('kind')!='polish':
            assert sha(j['input'])==j['input_sha256'];validate(j['input'],ids,section)
            for path,h in j.get('raw_inputs',{}).items():assert sha(path)==h
            receipt=Path(j['name']+'.done')
            if receipt.exists():
                assert sha(j['name']+'.raw')==receipt.read_text().strip()
            else:
                interruption=json.loads(Path(j['name']+'.interrupted.json').read_text())
                assert sha(j['name']+'.raw')==interruption['sha256']
                assert interruption['completed']==ids[:len(interruption['completed'])]
                retry=json.loads(Path(interruption['retry']+'.plan.json').read_text())
                assert list(retry['members'])==ids[len(interruption['completed']):]
            continue
        name=j['name'];d=Path(name)
        log=json.loads(Path(name+'.receipt.json').read_text())
        assert log['input']==j['members'] and set(log['cuda'])==set(ids)
        assert sha(name+'.raw')==log['sha256']
        for k,it in enumerate(log['steps']):
            stage=it['stage']
            if stage in ('dual','rebuild'):
                prefix=lambda i: str(((.46 if stage=='dual' else .39) if i in top else (.22 if stage=='dual' else .19)))+' 8 7 '
                inp=d/(stage+'.pfmt')
                assert inp.read_text()==''.join(encoded([i],section,'pfmt',prefix(i)) for i in ids)
                rows_out=list(record_stream(d/(stage+'.raw')))
                assert [i for i,p,pos in rows_out]==ids
            else:
                token='gpu' if stage=='cuda' else 'reverse'
                inp=d/(token+'.cases')
                assert inp.read_text()==encoded(ids,section,'cases')
                if stage=='cuda':
                    lines=(d/'gpu.log').read_text().splitlines()
                    assert any('RTX 5050' in s for s in lines)
                    assert [s.split()[2] for s in lines if s.startswith('GPU ')]==ids
                    rows_out=[r for s in lines if s.startswith('WIN ') for r in record_stream(d/s.split()[1])]
                else:
                    assert [s.split()[0] for s in (d/'reverse.log').read_text().splitlines()]==ids
                    rows_out=list(record_stream(d/'reverse.raw'))
            for i,p,pos in rows_out:
                replay(i,p)
                if len(p)<len(section[i]):
                    assert digest(p) not in excluded;section[i]=p
            assert it['hashes']=={i:digest(section[i]) for i in ids}
            inputs+=len(ids);searches+=1;artifacts[inp.as_posix()]=sha(inp)
        assert [x['stage'] for x in log['steps']]==['dual','rebuild','cuda','reverse128']
        assert log['final']==log['steps'][-1]['hashes']
    if preflight:
        print('verified earlier checkpoint',rev,'events',len(hist),'inputs',inputs)
        return
    for f in sorted(Path().glob('*.raw')):artifacts[f.name]=sha(f)
    for ext in ('*.py','*.sh','*.cpp','*.hpp','*.cfg'):
        for f in Path().glob(ext):artifacts[f.name]=sha(f)
    for name in ('wave','reverse','segments','repair_wave','kernels_sm_120.cubin','kernels.cu'):
        if Path(name).exists():artifacts[name]=sha(name)
    infra=b.parent/'00-alphaevolve-arena/sota_infra/bin'
    source=b.parent/'00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/vendor/slow_cooling'
    for f in [*(infra/x for x in ('gcg','triwalk','hyperwalk','dual','rebuild')),w.parent/'santa_astra_gpu_sniper/santa_sniper',source/'anneal.cfg',source/'reheat.cfg',seedfile,puzzles,verifier]:
        artifacts[str(f)]=sha(f)
    report=dict(**status(best),sha256=sha(FINAL),reproduced_sha256=sha('reproduced.csv'),admissions=len(hist),verified_checkpoints=rev,search_inputs=inputs,search_batches=searches,donor_archives=len(donors),artifacts=artifacts)
    Path('lineage.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='artifacts'})
if __name__=='__main__':certify()
