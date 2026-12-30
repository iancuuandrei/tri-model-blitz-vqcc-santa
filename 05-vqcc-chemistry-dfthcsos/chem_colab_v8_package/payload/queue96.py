# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Single-threaded CPU solvers. Each task is a separate CUDA-hidden interpreter."""
import os,subprocess,sys,json,time
from pathlib import Path
from working_set import limit_rss
limit_rss()
from concurrent.futures import ThreadPoolExecutor,as_completed
D=Path(__file__).parent.resolve()
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'))
def run(log,args):
    start=time.monotonic()
    with (D/(log+'.log')).open('a') as f:
        print('argv',args,file=f,flush=True)
        s=subprocess.run([sys.executable,'-u','-B',*map(str,args)],cwd=D,stdout=f,stderr=subprocess.STDOUT)
    print(log,s.returncode,round(time.monotonic()-start,1),flush=True)
    return s.returncode
def queue(tasks,n):
    failed=[]
    with ThreadPoolExecutor(n) as pool:
        jobs={pool.submit(run,log,args):log for log,args in tasks}
        for fut in as_completed(jobs):
            if fut.result():failed.append(jobs[fut])
    if failed:raise RuntimeError('failed '+', '.join(failed))
def fit(root,source,items,n):
    tasks=[];plan=[]
    for s in items:
        arm,rounds,tries,steps,kind=s.split('/')
        label=f'{root}_{arm}'
        args=['trial96.py',root,source,arm,rounds,tries,steps]
        if kind=='short':args+=['--screen']
        assert kind in ('short','full')
        if not (D/root/arm/'report.json').exists():tasks.append((label,args))
        plan.append(args)
    with (D/'commands96.jsonl').open('a') as f:print(json.dumps(dict(jobs=plan,workers=n)),file=f)
    queue(tasks,n)
def proof(root,profile,items,n):
    jobs=[];valid=[]
    for arm in items:
        folder=D/root/arm
        rc=json.loads((folder/'result.cpu.json').read_text())
        if not rc['passes']:continue
        valid.append(arm)
        cfg=json.loads((folder/'config.json').read_text())
        prev=json.loads((folder/'proof.json').read_text())['rows'] if (folder/'proof.json').exists() else None
        for k in range(15):
            if (folder/profile/f'B{k:02d}.json').exists():continue
            if prev:
                mode=cfg['batches'].get(str(k))
                goal={None:270 if k else 281,20:227,22:237,16:203,18:217,'omega':183,'local':132}[mode]
                if prev[k]['ccx']<=goal:continue
                if profile=='terminal' and mode:continue
            jobs.append((f'{root}_{arm}_{profile}_{k:02d}',['batch96.py',f'{root}/{arm}',profile,k]))
    jobs.sort(key=lambda t:(t[1][-1] not in (0,1),t[1][-1]))
    with (D/'commands96.jsonl').open('a') as f:print(json.dumps(dict(jobs=[t[1] for t in jobs],workers=n)),file=f)
    queue(jobs,n)
    for arm in valid:
        if run(f'{root}_{arm}_gather',['batch96.py',f'{root}/{arm}','gather']):raise ValueError(arm)
        p=json.loads((D/root/arm/'proof.json').read_text())
        print(arm,p['ccx'],p['projected_score'],flush=True)
if __name__=='__main__':
    func={'fit':fit,'proof':proof}[sys.argv[1]]
    func(sys.argv[2],sys.argv[3],sys.argv[5:],int(sys.argv[4]))

