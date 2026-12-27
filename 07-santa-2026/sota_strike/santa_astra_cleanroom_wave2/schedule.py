"""Finite campaign. Inherit slots only after the two gcg pilots release them.
All engine processes have exactly one compute worker. Admissions run between jobs.
"""
from batch import *
import collect
def slots():
    return 1+sum('TOTAL n 8 ' in Path(t+'.log').read_text() for t in ('deep0','deep1'))
def campaign():
    pr=merge(collect.archive()+[Path(x+'.raw') for x in ('deep0','deep1','pioneer')])
    tasks=[]
    fast=[i for i in rank if i not in top and gap[i]>1 and 75<=len(pr[i])<=207]
    large=sorted(top[25:],key=lambda i:(top.index(i)//55,0 if len(seed[i])<210 else 1,top.index(i)))
    # Distribute long unbroken cooling runs across every remaining high-gap puzzle.
    for j in range(0,len(large),3):
        part=large[j:j+3];idx=j//3
        if idx in [0,1,3,6,9,13,16,19,23,26,29,32,35,38,41,44,47,50,53,56]:
            a=sum(name.startswith('side') for name,*_ in tasks); sub=fast[28*a:28*(a+1)]
            if sub:tasks.append((f'side{a:02}',sub,.97,611380+a*1873,.44 if a%2 else .59,'hot' if a%2 else 'anneal',.105))
        cfg=['anneal','hot','reheat','anneal','lift','hot','anneal','reheat'][idx%8]
        tasks.append((f'horizon{idx:02}',part,60,441500+idx*9371,[.49,.37,.57,.45][idx%4],cfg,.29))
    Path('schedule.json').write_text(json.dumps(tasks,indent=2)+'\n')
    active=[]
    turns=0
    def event(*args):print(time.strftime('%H:%M:%S'),*args,flush=True)
    for name in ['deep0','deep1']:
        if 'TOTAL' in Path(name+'.log').read_text():event(name,'already done')
    while active or tasks:
        done=[(p,j) for p,j in active if p.poll() is not None]
        if done:
            to_merge=[]
            for p,j in done:
                name=j['name']
                assert p.returncode==0,(name,p.returncode,Path(name+'.log').read_text()[-500:])
                if j.get('kind')=='polish':
                    import polish
                    polish.complete(j)
                else:check(j)
                active.remove((p,j));to_merge.append(Path(name+'.raw'))
                turns+=1;event('completed',name)
            to_merge.extend([Path('deep0.raw'),Path('deep1.raw')])
            to_merge.extend(Path(j['name']+'.raw') for p,j in active if Path(j['name']+'.raw').exists())
            if turns%18==0:to_merge.extend(collect.archive())
            pr=merge(to_merge)
        if Path('hold').exists():tasks=[]
        while tasks and len(active)<slots():
            if Path('polish.ready').exists() and not any(j.get('kind')=='polish' for _,j in active):
                import polish
                block={i for _,ids,*_ in tasks for i in ids}
                block.update(i for _,j in active for i in j['members'])
                spec=polish.plan(pr,block,minimum=18)
                if spec:
                    active.append((polish.launch(spec),spec));event('polishing',spec['name'],len(spec['members']))
                    continue
            name,ids,sec,rng,rb,cfg,step=tasks.pop(0)
            if Path(name+'.done').exists():
                assert Path(name+'.done').read_text().strip()==sha(name+'.raw')
                pr=merge([Path(name+'.raw')])
                continue
            if Path(name+'.raw').exists():
                pr=merge([Path(name+'.raw')])
                completed=[t.split()[1] for t in Path(name+'.log').read_text().splitlines() if t.startswith('F ')]
                ids=[i for i in ids if i not in completed]
                if not ids:continue
                name+='r'+str(time.time_ns())
            spec=make_wave(name,ids,pr,sec,rng,rb,cfg,step)
            active.append((spawn(spec),spec));event('started',name,len(ids),sec,cfg,len(active),slots())
        if active:time.sleep(.6)
    event('finished')
if __name__=='__main__':campaign()
