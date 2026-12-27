"""Run the supplied annealer. Split off long tasks so a difficult register
schedule on one puzzle cannot hold up the whole set. Each lane uses one core."""
from campaign import *
from concurrent.futures import ThreadPoolExecutor
def lane_run(args):
    src,ids,name,engine,secs,seed,timeout=args
    stem=name
    with open(stem+'.jobs','w') as f:
        for i in ids:
            f.write(protocol(i,src[i],P,'gcg',secs,seed))
    raw=Path(stem+'.out')
    raw.write_text('')
    cmd=[exe/'gcg','--cfg',cfg/(engine+'.cfg'),'--threads','1','--puzzles',inputs,'--jobs',stem+'.jobs','--best','start.csv','--secs',str(secs),'--cyc',str(secs),'--repair','0.005','--rb','0.72','--out',raw]
    with open(stem+'.log','w') as log:
        try: rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=timeout).returncode
        except subprocess.TimeoutExpired: rc=124
    result={}
    if rc!=124:
        for k,old,prog in records(raw):
            assert k in ids and old==len(src[k])
            if len(prog)<len(src[k]):
                replay(P[k],prog)
                result[k]=prog
    return ids,rc,result
def run(src,ids,stem,engine,secs,nthreads,seed,timeout):
    assert 1<=nthreads<=3 and len(set(ids))==len(ids)
    assert Path(stem).name==stem
    Path(stem+'_logs').mkdir(exist_ok=True)
    data=src.copy()
    tasks=[];slow=[];t0=time.monotonic()
    for i in ids:
        replay(P[i],src[i])
        if len(src[i])>=160:
            tasks.append([i])
        else: slow.append(i)
    for j in range(0,len(slow),24): tasks.append(slow[j:j+24])
    tasks.sort(key=lambda t:(len(t)==1,len(src[t[0]])))
    jobs=[(src,x,stem+'_logs/'+x[0],engine,secs,seed,timeout if len(x)==1 else None) for x in tasks]
    ret={};wins=0
    with ThreadPoolExecutor(nthreads) as ex,open(stem+'.status','w') as f:
        for keys,rc,r in ex.map(lane_run,jobs):
            for i in keys:
                ret[i]=rc
                if i in r:wins+=1;data[i]=r[i]
                print(i,rc,len(src[i]),len(data[i]),file=f)
            f.flush()
            if len(ret)%50==0:
                print(stem,len(ret),Counter(ret.values()),total(data),round(time.monotonic()-t0,2),flush=True)
    write(stem+'.csv',data)
    report=dict(count=len(ret),engine=engine,codes=Counter(ret.values()),elapsed=time.monotonic()-t0,before=total(src),after=total(data),wins=wins,seconds=secs,threads=nthreads,seed=seed,timeout=timeout)
    print(report,flush=True)
    Path(stem+'.json').write_text(json.dumps(report,indent=2))
    return data
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('input');a.add_argument('stem')
    a.add_argument('--ids')
    a.add_argument('--threads',type=int,default=3)
    a.add_argument('--engine',default='anneal')
    a.add_argument('--sec',type=float,default=.1)
    a.add_argument('--seed',type=int,default=622548)
    a.add_argument('--timeout',type=float,default=.65)
    a.add_argument('--min',type=int,default=0);a.add_argument('--max',type=int,default=4096)
    x=a.parse_args();d=read(x.input)
    ids=Path(x.ids).read_text().split() if x.ids else [i for i in P if x.min<=len(d[i])<=x.max]
    run(d,ids,x.stem,x.engine,x.sec,x.threads,x.seed,x.timeout)
