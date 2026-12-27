"""Apply bounded scheduling to the existing GCG search without changes to the vendor tree."""
from campaign import *
def shortest(*names):
    files=[read(name) for name in names]
    assert all(set(p)==set(P) for p in files)
    return {k:min((p[k] for p in files),key=len) for k in P}
def solve(d,ids,tag,stage,sec,threads,seed):
    assert Path(tag).name==tag and stage in ('anneal','reheat') and 1<=threads<=3
    with open(tag+'.jobs','w') as f:
        for i in ids:
            replay(P[i],d[i])
            f.write(protocol(i,d[i],P,'gcg',sec,seed))
    t=time.monotonic()
    subprocess.run(['./bounded',inputs,tag+'.jobs',cfg/(stage+'.cfg'),str(sec),str(threads),tag+'.out',tag+'.stats',str(min(.04,.2*sec))],check=True)
    data=d.copy();wins=0
    for i,old,p in records(tag+'.out'):
        assert i in d and len(d[i])==old and len(p)<old
        replay(P[i],p);data[i]=p;wins+=1
    write(tag+'.csv',data)
    report=dict(count=len(ids),wins=wins,before=total(d),after=total(data),seconds=sec,stage=stage,threads=threads,seed=seed,elapsed=time.monotonic()-t)
    print(report,flush=True)
    Path(tag+'.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tag')
    a.add_argument('files',nargs='+')
    a.add_argument('--ids')
    a.add_argument('--threads',type=int,default=3)
    a.add_argument('--sec',type=float,default=.11)
    a.add_argument('--stage',default='reheat')
    a.add_argument('--seed',type=int,default=304973)
    x=a.parse_args();d=shortest(*x.files)
    ids=Path(x.ids).read_text().split() if x.ids else sorted(d,key=lambda k:-len(d[k]))
    solve(d,ids,x.tag,x.stage,x.sec,x.threads,x.seed)
