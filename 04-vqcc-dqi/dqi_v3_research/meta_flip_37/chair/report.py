# SPDX-License-Identifier: Apache-2.0
"""Read-only process check, append journal when asked. Reconcile only sealed windows."""
from pathlib import Path
import psutil, json, os, re, hashlib, datetime as dt, sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import verify_and_benchmark as verify
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
results=root/'results'
logs=root/'logs'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def proc(s,child):
    pid=s['child_pid' if child else 'pid']
    if not pid:return None
    try:
        p=psutil.Process(pid)
        if abs(p.create_time()-s['child_created' if child else 'runner_created'])>.05:return None
        if child:
            assert p.ppid()==s['pid'] and Path(p.exe()).resolve()==(root/s['engine']).resolve()
            assert p.cmdline()[1:3]==['--target',s['target']] and p.cmdline()[p.cmdline().index('--threads')+1]=='10'
        else:assert str(root/'supervisor.py')in p.cmdline()
        assert p.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS
        m=p.memory_info()
        assert m.peak_wset<100_000_000
        return dict(pid=pid,peak_bytes=m.peak_wset,cpu_s=round(sum(p.cpu_times()[:2]),3),threads=p.num_threads())
    except psutil.NoSuchProcess:return None
def check():
    s=read(results/'overnight_status.json')
    assert int((results/'overnight_runner.pid').read_text())==s['pid']
    assert s['threads']==10 and s['cuda_visible_devices']==''
    when=dt.datetime.now().astimezone()
    age=(when-dt.datetime.fromisoformat(s['updated_at'])).total_seconds()
    sup=proc(s,False);worker=proc(s,True)
    audit=verify.scan()
    sources=[]
    waves=(results/'waves.jsonl')
    if waves.exists():sources=[json.loads(line)for line in waves.read_text().splitlines()if line.strip()]
    agg={k:dict(waves=0,flips=0,duration=0,peak_bytes=0)for k in verify.base}
    unique=set()
    recent=None
    for i,w in enumerate(sources):
        assert w['wave']==i+1 and w['target']==list(verify.base)[i%3]
        assert w['seed'] not in unique
        unique.add(w['seed'])
        n=w['target'];out=agg[n];p=root/w['log']
        lines=p.read_text(encoding='utf-8').splitlines()
        assert w['stats']in lines and not any('[CRITICAL]'in line or '[ERROR]' in line for line in lines)
        assert f"target={n} best_R={w['verified_rank']} " in w['stats']
        assert verify.base[n]>=w['start_rank']>=w['verified_rank']>=audit['rank'][n]
        assert sha(root/w['engine'])==w['sha256']
        assert 0<w['peak_rss_bytes']<100_000_000
        out['waves']+=1
        out['flips']+=w['flips']
        out['duration']=round(out['duration']+w['duration'],2)
        out['peak_bytes']=max(w['peak_rss_bytes'],out['peak_bytes'])
        for name in ('AUG','BOUNDED','RELATIVE'):
            last=[x for x in lines if x.startswith('['+name+']')]
            if last:
                tags={k:int(v)for k,v in re.findall(r'([a-z_]+)=(\d+)(?= |$)',last[-1])}
                if name=='AUG':assert tags['bad']==0
                elif name=='BOUNDED':assert tags['invalid']==0
                else:assert tags['admitted']>=tags['outside']>=tags['deep']
                for k,v in tags.items():
                    old=out.get(name+'_'+k,0)
                    out[name+'_'+k]=max(old,v) if k=='max_distance' else old+v
    if s.get('log'):recent=(root/s['log']).read_text().splitlines()[-3:]
    lifts=[p.name for p in results.glob('lift_R*.txt')]
    if lifts:
        import lift
        lift.candidates()
    live=(s['state']=='running'and sup and worker and age<30)
    done=s['state']in('stopped','finished')and not worker
    decision='monitor' if live else 'finished' if done else 'inspect'
    if lifts or audit['records']:decision='inspect_record'
    entry=dict(time=when.isoformat(),state=s['state'],wave=s.get('wave'),target=s.get('target'),engine=s.get('engine'),
               supervisor=sup,worker=worker,heartbeat_age=round(age,2),completed=len(sources),
               rank=audit['rank'],records=list(audit['records']),lifts=lifts,decision=decision)
    if '--log' in sys.argv:
        with (logs/'checks.jsonl').open('a')as f:f.write(json.dumps(entry)+'\n')
    doc=dict(VERIFIED=dict(check=entry,completed_stats=agg,bank=audit,latest_log=recent),CERTIFIED='#76 unchanged',
             scope='Completed waves only. Internal reductions and projected deltas are not scores.')
    p=results/'summary.json'
    tmp=p.with_suffix('.next')
    tmp.write_text(json.dumps(doc,indent=2)+'\n')
    tmp.replace(p)
    print(json.dumps(doc,indent=2))
    if decision=='inspect':sys.exit(2)
if __name__=='__main__':check()