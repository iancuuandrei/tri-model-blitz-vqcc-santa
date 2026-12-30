# SPDX-License-Identifier: Apache-2.0
"""Bounded overnight supervisor. No use of shell, GPU, external services or global process operations."""
from pathlib import Path
import os, sys, time, subprocess as sp, hashlib, json, datetime as dt, re, traceback, msvcrt
root=Path(__file__).resolve().parent
os.chdir(root)
sys.path.insert(0,str(root))
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
for k in ('TEMP','TMP','TMPDIR'):os.environ[k]=str(root/'tmp')
import psutil, verify_and_benchmark as verify
from limit import limit_this_process
job=limit_this_process(84_000_000)
me=psutil.Process()
me.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
cpus=me.cpu_affinity()
assert len(cpus)>=10
now=lambda:dt.datetime.now(dt.timezone.utc).astimezone()
stamp=lambda:now().isoformat(timespec='seconds')
deadline=dt.datetime.fromisoformat('2026-12-30T08:00:00+02:00')
results=root/'results'
logs=root/'logs'
status=results/'overnight_status.json'
logfile=logs/'overnight_hunt.log'
hist=results/'waves.jsonl'
pidfile=results/'overnight_runner.pid'
stopfile=root/'STOP'
lock=(results/'overnight.lock').open('a+b')
lock.seek(0)
try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
except OSError:sys.exit('active supervisor locked')
def write(p,s):
    tmp=p.with_suffix(p.suffix+'.new')
    tmp.write_text(s,encoding='utf-8')
    for _ in range(10):
        try:tmp.replace(p); return
        except PermissionError:time.sleep(.12)
    tmp.replace(p)
def append(p,s):
    with p.open('a', encoding='utf-8') as f:f.write(s+'\n')
def note(s):append(logfile,f'[{stamp()}] {s}')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def remaining():return (deadline-now()).total_seconds()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def active_engine():
    cfg=read(root/'active.json')
    name=cfg['binary']
    if not re.fullmatch('[a-z][a-z0-9_]*[.]exe',name):raise ValueError(name)
    exe=root/name
    if digest(exe)!=cfg['sha256']:raise ValueError(f'wrong engine hash {exe}')
    return exe,cfg['sha256']
def get_count():return sum(1 for _ in hist.open('r')) if hist.exists() else 0
def snapshot(state,**kw):
    S.update(kw,state=state,updated_at=stamp(),supervisor_peak_rss_bytes=me.memory_info().peak_wset)
    write(status,json.dumps(S,indent=2)+'\n')
def verify_bank():
    s=verify.scan(promote=True)
    if S.get('records')!=s['records'] and s['records']:note('VERIFIED RECORDS '+json.dumps(s['records']))
    S.update(s)
def run(k):
    t=('wr12','mul12','mul24')[k%3]
    seconds=min(600,int(remaining()-3))
    if seconds<2:return False
    exe,h=active_engine()
    rng=2026123000+1009*(1+k//3)+131*(k%3)
    path=logs/f'{k+1:03}_{t}_{rng}_{time.time_ns()}.log'
    verify_bank()
    start_rank=S['rank'][t]
    cmd=[str(exe),'--target',t,'--seeds-dir',str(root/'seeds'),'--out',str(results),
         '--threads','10','--seconds',str(seconds),'--pool-cap','4096','--seed',str(rng)]
    info={'wave':k+1,'cycle':k//3+1,'target':t,'seed':rng,'seconds_requested':seconds,'started_at':stamp(),
          'engine':exe.name,'sha256':h,'log':str(path.relative_to(root)),'start_rank':start_rank}
    note(f'START {info}')
    with path.open('xb') as f:
        proc=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,creationflags=sp.BELOW_NORMAL_PRIORITY_CLASS|sp.CREATE_NO_WINDOW)
        try:
            child=psutil.Process(proc.pid)
            info['child_pid']=proc.pid
            info['child_created']=child.create_time()
            start=time.monotonic()
            peak=0
            fresh=set(results.glob('best_*.txt'))
            while proc.poll() is None:
                try:
                    mi=child.memory_info()
                    peak=max(peak,mi.peak_wset)
                    if peak>=100_000_000:raise MemoryError(peak)
                    if child.nice()!=psutil.BELOW_NORMAL_PRIORITY_CLASS:raise RuntimeError('priority')
                    if time.monotonic()-start>seconds+50:raise TimeoutError(t)
                    if stopfile.exists() or remaining()<=0:
                        proc.terminate();proc.wait(timeout=5)
                        verify_bank()
                        note('STOP by deadline or STOP file')
                        return False
                    changed=set(results.glob('best_*.txt'))
                    if changed!=fresh: verify_bank();fresh=changed
                    snapshot('running',**info,elapsed_s=round(time.monotonic()-start,1),peak_rss_bytes=peak,
                             rss_bytes=mi.rss,priority='BelowNormal',cpu_s=round(sum(child.cpu_times()[:2]),2))
                except psutil.NoSuchProcess:break
                try:proc.wait(timeout=4)
                except sp.TimeoutExpired:pass
            rc=proc.wait(timeout=5)
        finally:
            if proc.poll() is None:proc.kill();proc.wait(timeout=5)
    output=path.read_text(encoding='utf-8',errors='replace')
    if rc!=0 or '[CRITICAL]' in output or '[ERROR]' in output or '[FAIL]' in output:
        raise RuntimeError(f'{path} rc={rc} tail={output[-400:]}')
    done=[s for s in output.splitlines() if s.startswith('[DONE]')]
    if len(done)!=1 or 'threads=10 AVX512=1' not in output:raise ValueError(path)
    line=done[0]
    note(line)
    verify_bank()
    best=int(re.search(r'best_R=(\d+)',line)[1])
    if S['rank'][t]!=best or f'target={t} ' not in line:raise ValueError('record missing or wrong target')
    info.update(finished_at=stamp(),verified_rank=best,peak_rss_bytes=peak,stats=line,
                flips=int(re.search(r' flips=(\d+)',line)[1]),duration=float(re.search(r'elapsed=([\d.]+)s',line)[1]))
    append(hist,json.dumps(info))
    S.update(last_completed=info,completed=k+1)
    snapshot('verified',child_pid=None)
    return True
if __name__=='__main__':
    if remaining()<2 or stopfile.exists():sys.exit('window closed')
    if status.exists() and read(status).get('child_pid'):
        old=read(status)
        try:
            q=psutil.Process(old['child_pid'])
            if q.create_time()==old.get('child_created'):sys.exit('prior worker still active')
        except psutil.NoSuchProcess:pass
    k=get_count()
    S={'pid':os.getpid(),'runner_created':me.create_time(),'deadline':deadline.isoformat(),'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],
       'threads':10,'cpu_affinity':me.cpu_affinity(),'completed':k}
    write(pidfile,str(os.getpid())+'\n')
    note(f'SUPERVISOR {S}')
    try:
        verify_bank()
        snapshot('ready')
        while remaining()>4 and not stopfile.exists():
            if not run(k):break
            k+=1
        verify_bank()
        snapshot('stopped' if stopfile.exists() else 'finished',child_pid=None)
        note('END '+json.dumps(S['rank']))
    except BaseException:
        note(traceback.format_exc())
        snapshot('failed',error=traceback.format_exc(),child_pid=None)
        raise
