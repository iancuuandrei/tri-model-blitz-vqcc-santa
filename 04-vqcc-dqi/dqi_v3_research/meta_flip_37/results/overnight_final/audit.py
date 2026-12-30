# SPDX-License-Identifier: Apache-2.0
"""Read only local R37 evidence. No search, no circuit generation, no remote access."""
import ast, collections as co, datetime as dt, hashlib, json, os, re, sys, psutil
from decimal import Decimal
from pathlib import Path
out=Path(__file__).resolve().parent
r=out.parent
root=r.parent
logs=root/'logs'
assert root.name=='meta_flip_37' and r.name=='results' and os.environ['CUDA_VISIBLE_DEVICES']==''
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def js(f): return json.loads(f.read_bytes())
def lines(f): return f.read_text(encoding='utf-8-sig').splitlines()
def jl(f): return [json.loads(z) for z in lines(f) if z]
def stamp(v):
    x=dt.datetime.fromisoformat(v)
    assert x.utcoffset()==dt.timedelta(hours=2)
    return x
def one(items):
    assert len(items)==1
    return items[0]
def number(line,key):
    return int(re.search(r'\b'+key+r'=(\d+)\b',line)[1])
def bit_indices(x):
    while x:
        bit=x&-x
        yield bit.bit_length()-1
        x^=bit
def mul(x,y):
    # Shift-reduce in GF(4096), independent of the verifier's long division.
    z=0
    while y:
        if y&1:z^=x
        x=(x<<1)^(0x1053 if x&2048 else 0)
        y>>=1
    return z
def power(x,p):
    z=1
    while p:
        if p&1:z=mul(z,x)
        x=mul(x,x);p>>=1
    return z
def ext(x,y):
    a,b=x&4095,x>>12
    c,d=y&4095,y>>12
    ac=mul(a,c)
    return (ac ^ mul(2048,mul(b,d))) | ((ac ^ mul(a^b,c^d))<<12)
def result(t,x,y):
    if t=='mul12':return mul(x,y)
    if t=='wr12':return mul(x,y)|(mul(x,mul(y,y))<<12)
    if t=='mul24':return ext(x,y)
    assert t=='lift'
    a,b=x&4095,x>>12
    u,v=y&4095,y>>12
    a2,b2=mul(a,a),mul(b,b)
    return mul(a,u)|(mul(a2,u)<<12)|(mul(b,v)<<24)|(mul(b2,v)<<36)|(mul(a2^b2,u^v)<<48)
dims={'wr12':(12,24),'mul12':(12,12),'mul24':(24,24),'lift':(24,60)}
truth={t:[result(t,1<<i,1<<j) for i in range(n) for j in range(n)] for t,(n,b) in dims.items()}
def check(t,terms):
    n,b=dims[t]
    # One integer per output direction, packed over all ordered basis pairs.
    plane=[0]*b
    for u,v,w in terms:
        assert 0<u<1<<n and 0<v<1<<n and 0<w<1<<b
        product=sum(v<<(n*i) for i in bit_indices(u))
        for j in bit_indices(w):plane[j]^=product
    for j in range(b):
        assert plane[j]==sum(((v>>j)&1)<<i for i,v in enumerate(truth[t])),(t,j)
def lin(a,v):
    y=0
    for i in bit_indices(v):y^=a[i]
    return y
def rank(a):
    rows={}
    for v in a:
        while v:
            j=v.bit_length()
            if j not in rows:
                rows[j]=v;break
            v^=rows[j]
    return len(rows)
def conj(x):return x^(x>>12)
def kap(a):return 2048^(2*a)^mul(2*a,2*a)
def maps_check():
    doc=js(r/'transport_check.json')
    assert sha(r/'transport.json')==doc['maps_sha256']
    maps=js(r/'transport.json')
    assert set(maps)=={'68','76'}
    roots=[]
    for i in range(24):
        v=1<<i
        for _ in range(23):v=ext(v,v)
        assert ext(v,v)==1<<i
        roots.append(v)
    cases=0
    for key,rows in maps.items():
        assert len(rows)==len(set(tuple(t['id']) for t in rows))==180
        for row in rows:
            a,j,kind,u,v,t0,t1=row['id']
            t=t0|(t1<<12)
            c=power(kap(u)^kap(v),2048)
            assert c
            if kind=='B':t^=power(c,4094)
            else:assert kind=='A';c=1
            assert row['t']==t and row['scale']==c
            X,N,W=row['X'],row['N'],row['W']
            assert list(map(len,(X,N,W)))==[24,24,60]
            assert list(map(rank,(X,N,W)))==[24,24,48]
            for i,z in enumerate(roots):
                g=ext(t,z)^conj(z)
                for k in range(24):
                    n=1<<k
                    calc=lin(W,result('lift',X[i],N[k]))
                    direct=ext(1<<i,n)|(ext(c,ext(g,n)^conj(ext(z,n)))<<24)
                    assert calc==direct
                    cases+=1
    return dict(local_maps=360,pairs=cases,bit_mask_equalities=cases*48,
        scope='Independent re-evaluation from saved X, N, W and chart coordinates. No full decoder qualification.')
def scheme_check(bank):
    ranks=co.defaultdict(co.Counter);pairs=co.Counter();standard={}
    bp=js(r/'bit_proof.json')['VERIFIED']
    masks={x['filename']:x for x in bp['seeds']}
    for f in sorted((root/'seeds').glob('*.txt')):
        t=f.name.split('_')[0]
        rows=[tuple(map(int,line.split())) for line in lines(f) if line.strip()]
        n,b=dims[t];k=len(rows)-1
        assert rows[0]==(n,n,b,k)
        check(t,rows[1:])
        assert sha(f)==masks[f.name]['sha256'] and k==masks[f.name]['ccx']
        ranks[t][k]+=1;pairs[t]+=n*n;standard[f.name]=sha(f)
    assert len(masks)==len(standard)==77 and bp['errors']==0
    assert hashlib.sha256(json.dumps(standard,sort_keys=True).encode()).hexdigest()==bank['bank_sha256']
    assert {t+'_r'+str(k):n for t,rr in ranks.items() for k,n in rr.items()}==bank['verified_bank']
    assert {t:min(c)for t,c in ranks.items()}==bank['rank']
    lm=js(r/'lift_manifest.json')
    file=r/'universal_bank.dat'
    assert sha(file)==lm['sha256']
    assert hashlib.sha256(json.dumps(truth['lift']).encode()).hexdigest()==lm['truth']
    data=lines(file);n=int(data[0])
    assert n==lm['seeds']==50 and len(data)==1+n*166
    unique=set()
    for i in range(n):
        terms=[tuple(map(int,z.split()))for z in data[1+i*166:1+(i+1)*166]]
        check('lift',terms);unique.add(tuple(sorted(terms)))
        ranks['lift'][166]+=1;pairs['lift']+=576
    assert len(unique)==50
    assert not list(r.glob('lift_R*.txt')) and not list(r.glob('best_*.txt'))
    return dict(standard_schemes=len(standard),standard_basis_pairs=sum(pairs.values())-pairs['lift'],
                common_schemes=n,common_basis_pairs=pairs['lift'],by_rank=dict(ranks),basis_pairs_by_target=pairs,
                bank_sha256=bank['bank_sha256'],lift_sha256=lm['sha256'],mismatches=0)

def reconcile():
    now=dt.datetime.now().astimezone()
    S=js(r/'overnight_status.json');C=js(r/'summary.json')['VERIFIED']
    audit=js(out/'verification.json')
    assert audit==C['bank']==js(r/'bank_check.json')
    assert S['rank']==audit['rank']=={'wr12':62,'mul12':42,'mul24':99}
    assert S['bank_sha256']==audit['bank_sha256']
    assert not audit['records'] and not S['records'] and not C['check']['lifts']
    assert S['state']==C['check']['decision']=='finished'
    assert C['check']['supervisor'] is None and C['check']['worker'] is None
    assert S['child_pid'] is None and S['pid']==int((r/'overnight_runner.pid').read_text())
    assert S['threads']==10 and S['cuda_visible_devices']=='' and S['priority']=='BelowNormal'
    task=js(out/'monitor.json')
    assert task['scheduledTaskId']==js(r/'schedule.json')['scheduledTaskId']
    assert task['matched'] and task['enabled'] is False and task['nextRunAt'] is None
    waves=jl(r/'waves.jsonl');checks=jl(logs/'checks.jsonl');log=lines(logs/'overnight_hunt.log')
    assert len(waves)==40==S['completed']==C['check']['completed']
    assert waves[-1]==S['last_completed']
    assert log[0][28:].startswith('SUPERVISOR ') and log[-1][28:].startswith('END ')
    sup=ast.literal_eval(log[0].split('SUPERVISOR ',1)[1])
    assert sup['pid']==S['pid'] and sup['runner_created']==S['runner_created']
    assert len(log)==2*len(waves)+2 and json.loads(log[-1].split('END ',1)[1])==S['rank']
    assert all(f.stat().st_size==0 for f in logs.glob('err_*.log'))
    assert len({w['seed']for w in waves})==len(waves)
    assert len({w['log']for w in waves})==len(waves)
    assert {(root/w['log']).resolve()for w in waves}=={p.resolve()for p in logs.glob('[0-9][0-9][0-9]_*.log')}
    assert all(not x.exists() for x in [root/'STOP',r/'summary.next'])
    assert not list(r.glob('*.tmp'))
    proc=[(S['pid'],S['runner_created'])]+[(w['child_pid'],w['child_created'])for w in waves]
    for pid,born in proc:
        try:
            p=psutil.Process(pid)
            assert abs(p.create_time()-born)>.05,('still active',pid)
        except psutil.NoSuchProcess:pass
    totals=co.Counter();targets=co.defaultdict(co.Counter);engines=co.Counter()
    gaps=[];overheads=[];peaks=[];unique=co.defaultdict(set)
    interval_start=stamp(log[0][1:26]);end=stamp(S['updated_at'])
    assert stamp(log[-1][1:26])==end<=stamp(S['deadline'])<=now
    assert 0<interval_start.timestamp()-S['runner_created']<2
    for i,w in enumerate(waves):
        tag=w['target'];path=root/w['log'];start=stamp(w['started_at']);finish=stamp(w['finished_at'])
        assert w['wave']==i+1 and tag==('wr12','mul12','mul24')[i%3]
        assert w['seconds_requested']==(600 if i<39 else 258)
        assert w['seed']==2026123000+1009*(1+i//3)+131*(i%3)
        assert w['start_rank']==w['verified_rank']==S['rank'][tag]
        assert w['sha256']==sha(root/w['engine'])
        assert log[1+2*i].startswith('['+w['started_at']+'] START ')
        started=ast.literal_eval(log[1+2*i].split(' START ',1)[1])
        assert all(w[k]==v for k,v in started.items())
        assert log[2+2*i].endswith('] '+w['stats'])
        assert start<=stamp(log[2+2*i][1:26])<=finish
        details=lines(path)
        assert len([z for z in details if z.startswith('[START]')])==1
        assert len([z for z in details if z.startswith('[DONE]')])==1
        assert details[-1]==w['stats'] and all(z.startswith(('[START]','[AUG]','[RELATIVE]','[BOUNDED]','[DONE]')) for z in details)
        n,b=dims[tag]
        assert f'target={tag} dims={n}x{n}x{b} start_best_R={S["rank"][tag]} 'in details[0]
        assert number(details[0],'threads')==10 and 'AVX512=1'in details[0]
        assert number(details[0],'seeds')=={'wr12':50,'mul12':12,'mul24':15}[tag]
        assert int(re.search(r'\bduration=(\d+)s\b',details[0])[1])==w['seconds_requested']
        assert number(details[-1],'best_R')==S['rank'][tag] and number(details[-1],'flips')==w['flips']
        dur=Decimal(re.search(r'elapsed=([\d.]+)s',details[-1])[1])
        assert dur==Decimal(str(w['duration'])) and dur>=w['seconds_requested']-Decimal('.01')
        assert start.timestamp()-.01<=w['child_created']<=finish.timestamp()
        if i:gaps.append(int((start-stamp(waves[i-1]['finished_at'])).total_seconds()))
        overheads.append(round((finish-start).total_seconds()-float(dur),2))
        d=targets[tag];d['waves']+=1;d['flips']+=w['flips'];d['engine_s']+=dur
        d['max_rss']=max(d['max_rss'],w['peak_rss_bytes'])
        assert 0<w['peak_rss_bytes']<100_000_000
        peaks.append(float(re.search(r'peak_RSS=([\d.]+)MB',details[-1])[1]))
        engines[w['engine']]+=1;unique[tag].add(w['seed'])
        for marker in ('AUG','BOUNDED','RELATIVE'):
            p=[z for z in details if z.startswith('['+marker+']')]
            expected={'AUG':i>=1,'BOUNDED':i>=2,'RELATIVE':i>=3 and tag!='mul24'}[marker]
            assert bool(p)==expected,(i,marker)
            if not p:continue
            last=dict(f.split('=',1)for f in p[-1].split()[1:])
            if marker=='BOUNDED':
                assert all(number(z,'invalid')==0 for z in p)
                assert [number(z,'trials') for z in p]==sorted(number(z,'trials')for z in p)
                assert sum(map(int,last['k'].split(',')))==int(last['trials'])
                assert sum(map(int,last['solved'].split(',')))==int(last['shorter'])+int(last['lift_shorter'])
                assert int(last['trials'])==sum(int(last[k]) for k in ('excluded','skipped','capped','shorter','lift_shorter'))
                for k,v in zip(range(10,15),last['k'].split(',')):totals['size_'+str(k)]+=int(v)
            if marker=='AUG':assert last['bad']=='0'
            for k,v in last.items():
                if not v.isdecimal():continue
                key=marker+'_'+k
                if k=='max_distance':
                    d[key]=max(d[key],int(v));continue
                d[key]+=int(v);totals[key]+=int(v)
    for tag,d in targets.items():
        stated=dict(C['completed_stats'][tag]);stated['engine_s']=stated.pop('duration')
        stated['max_rss']=stated.pop('peak_bytes')
        d['engine_s']=float(d['engine_s'])
        assert dict(d)==stated,(tag,d,stated)
    for c in checks:
        assert c['decision']=='monitor' and c['state']=='running' and c['rank']==S['rank']
        assert not c['lifts'] and not c['records'] and c['supervisor']['pid']==S['pid']
        w=waves[c['wave']-1]
        assert c['worker']['pid']==w['child_pid'] and c['target']==w['target'] and c['engine']==w['engine']
        assert w['child_created']<=stamp(c['time']).timestamp()<=stamp(w['finished_at']).timestamp()+1
        assert c['heartbeat_age']<30 and c['worker']['peak_bytes']<100_000_000
    assert len(checks)==16 and min(gaps)>=0
    assert max(peaks)*1048576<100000000
    files=[root/'PROOFS.sha256',root/'NIGHT.md',root/'DISTANCE.md',root/'verify_and_benchmark.py',
           r/'overnight_status.json',r/'overnight_runner.pid',r/'waves.jsonl',r/'schedule.json',
           logs/'checks.jsonl',logs/'overnight_hunt.log',logs/'releases.jsonl']+[root/w['log'] for w in waves]
    digest={f.relative_to(root).as_posix():sha(f)for f in files}
    counts=dict(waves=len(waves),starts=len(waves),done=len(waves),checks=len(checks),supervisor_instances=1,
             first=interval_start.isoformat(),last=end.isoformat(),deadline=S['deadline'],
             engine_s=round(sum(d['engine_s'] for d in targets.values()),2),
             wall_s=int((end-interval_start).total_seconds()),max_gap_s=max(gaps),gap_s_distribution=dict(co.Counter(gaps)),
             largest_wave_overhead_s=max(overheads),largest_poll_age_s=max(c['heartbeat_age']for c in checks),
             pid_and_creation_pairs_checked=len(proc),processes_still_running=0,
             runner_pid=S['pid'],runner_created=S['runner_created'],last_engine_pid=waves[-1]['child_pid'],last_engine_created=waves[-1]['child_created'],
             peak_supervisor_bytes=S['supervisor_peak_rss_bytes'],max_engine_sampled_bytes=max(w['peak_rss_bytes']for w in waves),
             max_engine_logged_MiB=max(peaks),flips=sum(w['flips']for w in waves),workers=10,distinct_rng_seeds=sum(map(len,unique.values())))
    assert totals['BOUNDED_lift_shorter']==0
    return dict(operational=counts,versions=engines,by_target=targets,counters=totals,source_sha256=digest,rank=S['rank'],
                schemes=scheme_check(audit),transport=maps_check(),verified_records=0,proven_new_T_savings=0,
                scoring='Unchanged certified reference #76. No new decoder built or scored.',monitor_disabled=True)
if __name__=='__main__':
    data=reconcile()
    print(json.dumps({k:v for k,v in data.items() if k!='source_sha256'},indent=2))
    dest=out/'audit.json'
    if dest.exists():assert js(dest)==json.loads(json.dumps(data))
    else:
        with dest.open('x',encoding='utf-8',newline='\n') as f:f.write(json.dumps(data,indent=2)+'\n')
