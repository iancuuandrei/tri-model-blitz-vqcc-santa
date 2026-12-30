# SPDX-License-Identifier: Apache-2.0
"""Escalate promising initial grids to longer fixed-assignment continuation."""
from queue96 import *
from primary98 import primary
import concurrent.futures as cf
def main():
    n=int(sys.argv[1])
    assert 1<=n<=3
    remain=[s.split('/')[0] for s in primary]
    wall=time.monotonic()+70*60
    failed=[]
    tasks={}
    plan=D/'resolver.plan.jsonl'
    assert not plan.exists()
    with cf.ThreadPoolExecutor(n) as pool:
        while remain or tasks:
            for job in list(tasks):
                if job.done():
                    name=tasks.pop(job)
                    if job.result():failed.append(name)
            if time.monotonic()>wall:raise TimeoutError(remain)
            for arm in list(remain):
                if len(tasks)>=n:break
                p=D/'arms'/arm
                if not (p/'report.json').exists():continue
                data=json.loads((p/'result.cpu.json').read_text())
                r=json.loads((p/'coupled0.cpu.json').read_text())
                e2=1000*r['official']['error_2']
                remain.remove(arm)
                if data['passes']:continue
                if e2<=21.05:iters=6
                elif e2<=21.7:iters=4
                elif e2<=22.25:iters=2
                else:iters=0
                arg=['jointfit96.py','arms/'+arm+'/coupled0.npz',arm+'fit',str(iters)] if iters else ['single98.py',arm]
                name='newfit_'+arm
                with plan.open('a') as f:print(json.dumps(dict(log=name,args=arg,workers=n,starting_mHa=e2)),file=f)
                tasks[pool.submit(run,name,arg)]=name
            if remain or tasks:time.sleep(6)
    if failed:raise RuntimeError(failed)
if __name__=='__main__':main()
