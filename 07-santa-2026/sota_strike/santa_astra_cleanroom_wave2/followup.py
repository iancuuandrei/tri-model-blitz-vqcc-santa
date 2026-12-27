"""Focused recovery from first-pass raw sets, pressure windows, and a bounded secondary sweep."""
from batch import *
import collect,polish,report
from repair_probe import try_repair
def queue(tasks):
    """Use up to three active solver workers. Check and merge between launches."""
    pr=restore()[0];active=[]
    while tasks or active:
        ended=[(p,j) for p,j in active if p.poll() is not None]
        if ended:
            ready=[]
            for p,j in ended:
                if p.returncode!=0:
                    for peer,_ in active:
                        if peer.poll() is None:peer.wait()
                    raise RuntimeError((j['name'],p.returncode))
                check(j);active.remove((p,j));ready.append(Path(j['name']+'.raw'))
            pr=merge(ready)
        while tasks and len(active)<(2 if Path('reserve.slot').exists() else 3):
            label,ids,time_per,rng,rb,cfg,step,exe=tasks.pop(0)
            if Path(label+'.done').exists():
                assert sha(label+'.raw')==Path(label+'.done').read_text().strip()
                pr=merge([Path(label+'.raw')]);continue
            if Path(label+'.raw').exists():
                pr=merge([Path(label+'.raw')])
                finished=[line.split()[1] for line in Path(label+'.log').read_text().splitlines() if line.startswith('F ')]
                ids=[i for i in ids if i not in finished]
                if not ids:continue
                label+='r'+str(time.time_ns())
            spec=make_wave(label,ids,pr,time_per,rng,rb,cfg,step,exe)
            print(time.strftime('%H:%M:%S'),label,len(ids),exe,time_per,flush=True)
            active.append((spawn(spec),spec))
        if active:time.sleep(.4)
    return pr
def execute():
    inputs=collect.archive()
    for x in ('windowpilot','rescuepilot'):
        if Path(x+'.done').exists():inputs.append(Path(x+'.raw'))
    pr=merge(inputs)
    info=report.metrics()
    assert info['deep_top200']==200
    if not Path('repair_wave').exists():subprocess.run(WSL+['bash build_repair.sh'],check=True)
    if not Path('rescuefinal.done').exists():
        old=set(json.loads(Path('rescuepilot.plan.json').read_text())['raw_inputs']) if Path('rescuepilot.plan.json').exists() else set()
        files=sorted(f for f in Path().glob('horizon*.raw') if f.with_suffix('.done').exists() and str(f) not in old)
        if files:try_repair('rescuefinal',pr,files,0)
    if Path('rescuefinal.done').exists():pr=merge([Path('rescuefinal.raw')])
    tasks=[]
    # Concentrate on the large rows where whole-graph annealing stalled.
    # Run a full second attempt on the initial 22 with the new register repair.
    for a in range(0,22,4):
        ids=top[a:min(22,a+4)]
        tasks.append((f'focus{a:02}',ids,12,85383+a*5431,.48,'anneal',.15,'repair_wave'))
    dense=[i for i in top if len(pr[i])>=215 and (len(seed[i])-len(pr[i])<6)]
    for a in range(0,len(dense),10):
        ids=dense[a:a+10]
        tasks.append((f'window{a:03}',ids,4.6,76561+a*7927,.46,'hot',.11,'segments'))
    Path('followup_plan.json').write_text(json.dumps(tasks,indent=2)+'\n')
    pr=queue(tasks)
    info=report.metrics()
    # Reserve time for the dual/rebuild and CUDA passes on additional wins.
    high=info['timed_top200_seconds'];low=info['timed_search_seconds']-high
    allowance=max(0,high*(.15/.85)-low-275)
    other=[i for i in rank if i not in top and 78<=len(pr[i])<=205 and len(pr[i])>target[i]+4]
    other.sort(key=lambda i:-(len(pr[i])-target[i])*(1.05 if 115<=len(pr[i])<188 else .75))
    seconds=min(2.7,allowance/360*.7)
    if seconds>=.3:
        tasks=[(f'broad{a:03}',other[a:a+30],round(seconds,3),973561+a*7593,.51,'anneal' if a%60 else 'hot',.18,'repair_wave') for a in range(0,min(360,len(other)),30)]
        Path('broad_plan.json').write_text(json.dumps(tasks,indent=2)+'\n')
        pr=queue(tasks)
    pr=merge(collect.archive())
    polish.finish()
    print('followup finished',flush=True)
if __name__=='__main__':execute()
