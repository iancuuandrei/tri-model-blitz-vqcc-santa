"""One slot performs dual, rebuild, CUDA split-22 search and width-128 reverse beam, in order."""
from batch import *
def processed():
    passed=set()
    for f in Path().glob('polish*.receipt.json'):
        a=json.loads(f.read_text())
        for s in ('input','final'):
            passed.update(a[s].items())
    return passed
def plan(pr,block=(),minimum=1):
    seen=processed()
    ids=[i for i in rank if i not in block and len(pr[i])<len(seed[i]) and (i,digest(pr[i])) not in seen]
    if len(ids)<minimum:return
    ids=ids[:24]
    name='polish'+str(len(list(Path().glob('polish*.plan.json')))).zfill(3)
    path=Path(name);path.mkdir()
    j=dict(name=name,kind='polish',members={i:digest(pr[i]) for i in ids},checkpoint=json.loads(Path('head.json').read_text())['checkpoint'])
    Path(name+'.plan.json').write_text(json.dumps(j,indent=2)+'\n')
    return j
def launch(j):
    name=j['name']
    with open(name+'.log','w') as f:
        return subprocess.Popen([sys.executable,'-B','-u','polish.py','worker',name],stdout=f,stderr=subprocess.STDOUT)
def complete(j):
    name=j['name']
    d=json.loads(Path(name+'.receipt.json').read_text())
    assert d['input']==j['members'] and set(d['final'])==set(j['members'])
    assert d['sha256']==sha(name+'.raw')
def worker(j):
    t0=time.monotonic();name=j['name'];d=Path(name)
    if Path('supplement.request').exists() and not Path('supplement.done').exists():
        # The sequential follow-up coordinator is blocked on this worker. It
        # reloads head.json before its next admission. Keep this batch bound
        # to its initial input and queue newer winners for their own polish.
        import collect
        merge(collect.archive())
        Path('supplement.done').write_text(name+'\n')
    if all(Path(f'extra{k}.done').exists() for k in (0,1)) and not Path('extra.admitted').exists():
        for k in (0,1):assert Path(f'extra{k}.done').read_text().strip()==sha(f'extra{k}.raw')
        merge([Path('extra0.raw'),Path('extra1.raw')])
        Path('extra.admitted').write_text(name+'\n')
    if Path('probe.request').exists() and not Path('probe.started').exists():
        # Use this worker's slot serially. The arithmetic trial has separate
        # files and is admitted by the same verifier after the regular batch.
        Path('probe.started').write_text(name+'\n')
        with open('probe.status','w') as f:
            trial=subprocess.run([sys.executable,'-B','-u','probe.py',j['checkpoint']],stdout=f,stderr=subprocess.STDOUT)
        print('window trial',trial.returncode,flush=True)
    if Path('repair.request').exists() and not Path('repair.started').exists():
        Path('repair.started').write_text(name+'\n')
        with open('repair.status','w') as f:
            trial=subprocess.run([sys.executable,'-B','-u','repair_probe.py',j['checkpoint']],stdout=f,stderr=subprocess.STDOUT)
        print('regeneration trial',trial.returncode,flush=True)
    pr=programs(Path('checkpoints')/j['checkpoint']/'best.csv')
    ids=list(j['members'])
    assert all(digest(pr[i])==j['members'][i] for i in ids)
    log=dict(input=j['members'],steps=[],wins=[],commands=[])
    rec=[]
    def execute(command):
        log['commands'].append(command)
        subprocess.run(WSL+['source env.sh; '+command],check=True)
    def consider(stage,i,p,origin):
        if i not in j['members']:raise ValueError(i)
        replay(i,p)
        if len(p)>=len(pr[i]):return
        h=digest(p)
        if h in excluded:raise ValueError('collision '+i)
        event=dict(id=i,before=len(pr[i]),after=len(p),method=stage,hash=h,origin=str(origin))
        log['wins'].append(event);rec.append((i,len(pr[i]),p))
        print(stage,i,len(pr[i]),len(p),flush=True);pr[i]=p
    def seal(stage,sec):
        item=dict(stage=stage,elapsed=time.monotonic()-sec,hashes={i:digest(pr[i]) for i in ids})
        if log['steps'] and log['steps'][-1]['hashes']==item['hashes']:pass
        elif not log['steps'] and j['members']==item['hashes']:pass
        else:
            f=d/(stage+'.csv')
            emit(f,pr);verify(f,sum(map(len,pr.values())),d/(stage+'.verify.log'))
            item['verified']=sha(f)
        log['steps'].append(item)
        print(stage,round(item['elapsed'],2),'seconds',flush=True)
    if not Path('reverse').exists():
        execute('g++ -std=c++20 -O3 -march=native -pthread -idirafter "$sniper" reverse.cpp -o reverse.next 2>reverse.build.log && mv -- reverse.next reverse')
    for s,k in [('dual',815723),('rebuild',591367)]:
        start=time.monotonic();params=f'{s}.pfmt'
        shards=3 if Path('parallel_polish.ready').exists() and len(ids)>=9 else 1
        width=(len(ids)+shards-1)//shards
        with (d/params).open('wb') as out:
            for idx,i in enumerate(ids):
                secs=(.46 if s=='dual' else .39) if i in top else (.22 if s=='dual' else .19)
                blocks(d/'one.pfmt',[i],pr,f'{secs} 8 7 ')
                data=(d/'one.pfmt').read_bytes();out.write(data)
                if shards>1:
                    with (d/f'{s}.{idx//width}.pfmt').open('ab' if idx%width else 'wb') as part:part.write(data)
        if shards==1:
            execute(f'"$bin/{s}" {k+int(name[6:])*1987} <{name}/{params} >{name}/{s}.raw 2>{name}/{s}.log')
        else:
            commands=['pids=()']
            for jx in range(shards):
                fn=f'{name}/{s}.{jx}'
                commands.append(f'"$bin/{s}" {k+int(name[6:])*1987+7919*jx} <{fn}.pfmt >{fn}.part 2>{fn}.log & pids+=("$!")')
            commands.append('rc=0; for pid in "${pids[@]}"; do wait "$pid" || rc=1; done; test "$rc" = 0')
            commands.append('cat '+' '.join(f'{name}/{s}.{jx}.part' for jx in range(shards))+f' >{name}/{s}.raw')
            execute('; '.join(commands))
        done=[]
        for i,p,pos in record_stream(d/(s+'.raw')):
            done.append(i);consider(s,i,p,str(d/(s+'.raw'))+'@'+str(pos))
        assert done==ids,(s,len(done),len(ids))
        seal(s,start)
    start=time.monotonic();blocks(d/'gpu.cases',ids,pr,gpu=True)
    execute(f'cp kernels.cu {name}/; cp kernels_sm_120.cubin {name}/; cd {name}; "$sniper/santa_sniper" gpu 1 {len(ids)} gpu.cases >gpu.log 2>&1')
    lines=(d/'gpu.log').read_text().splitlines();gpu=[s.split() for s in lines if s.startswith('GPU ')]
    assert [t[2] for t in gpu]==ids and any('RTX 5050' in s for s in lines)
    log['cuda']={t[2]:dict(cones=int(t[3]),five_step=int(t[4]),hits=int(t[6]),saved=int(t[7]),elapsed=float(t[8])) for t in gpu}
    for l in lines:
        if l.startswith('WIN '):
            f=d/l.split()[1]
            assert d.resolve() in f.resolve().parents
            r=json.loads(f.read_text());consider(r['method'],r['id'],r['program'],f)
    seal('cuda',start)
    start=time.monotonic();blocks(d/'reverse.cases',ids,pr,gpu=True)
    execute(f'./reverse <{name}/reverse.cases >{name}/reverse.raw 2>{name}/reverse.log')
    assert [s.split()[0] for s in (d/'reverse.log').read_text().splitlines()]==ids
    for i,p,_ in record_stream(d/'reverse.raw'):consider('reverse128',i,p,d/'reverse.raw')
    seal('reverse128',start)
    with (d/'out').open('w',newline='\n') as f:
        for i,n,p in rec:
            print('R',i,n,len(p),file=f)
            for x in p:print(*x,file=f)
    os.replace(d/'out',name+'.raw')
    log.update(sha256=sha(name+'.raw'),elapsed=time.monotonic()-t0,final={i:digest(pr[i]) for i in ids})
    Path(name+'.receipt.json').write_text(json.dumps(log,indent=2)+'\n')
    print('finished',name,len(ids),round(time.monotonic()-t0,2),flush=True)
def finish():
    pr=merge(sorted(Path().glob('polish*.raw')))
    while (j:=plan(pr)):
        p=launch(j);ret=p.wait()
        if ret:raise RuntimeError(j['name'])
        complete(j)
        pr=merge([Path(j['name']+'.raw')])
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':worker(json.loads(Path(sys.argv[2]+'.plan.json').read_text()))
    elif len(sys.argv)>1 and sys.argv[1]=='finish':finish()
    else:raise ValueError('Please supply worker or finish')
