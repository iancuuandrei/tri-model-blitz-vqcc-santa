"""Exercise the installed single-root rebuilder on the long clean-room rows."""
from bounded import *
def attempt(tag,paths,effort,budget,threads):
    d=shortest(*paths);r=d.copy()
    initial=read('start.csv');ids=[k for k in P if len(initial[k])>=150]
    assert 1<=threads<=3 and Path(tag).name==tag
    proc=[];t0=time.monotonic()
    for part in range(threads):
        stem=tag+str(part)
        with open(stem+'.in','w') as f:
            for k in ids[part::threads]:
                replay(P[k],d[k])
                print(budget,effort,24,file=f)
                f.write(protocol(k,d[k],P,'rebuild',budget,0))
        with open(stem+'.in') as f,open(stem+'.out','w') as dest,open(stem+'.err','w') as err:
            proc.append(subprocess.Popen([exe/'rebuild',str(91306+part)],stdin=f,stdout=dest,stderr=err))
    codes=[p.wait() for p in proc];seen=set()
    for j in range(threads):
        with open(tag+str(j)+'.out') as lines:
            for line in lines:
                if not line.startswith('O '):continue
                _,k,old,n,*_=line.split()
                assert int(old)==len(d[k])
                while next(lines).strip()!='E':pass
                q=[]
                for a in range(int(n)):
                    op,x,y,o=next(lines).split()
                    q.append([op,int(x),int(y),int(o)])
                seen.add(k)
                if len(q)<len(r[k]):
                    replay(P[k],q);r[k]=q
    write(tag+'.csv',r)
    report=dict(count=len(ids),seen=len(seen),codes=codes,before=total(d),after=total(r),wins=sum(len(r[k])<len(d[k]) for k in ids),elapsed=time.monotonic()-t0,effort=effort,budget=budget,threads=threads)
    print(report,flush=True)
    Path(tag+'.json').write_text(json.dumps(report,indent=2))
    assert seen==set(ids) and all(c==0 for c in codes)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('tag')
    a.add_argument('files',nargs='+')
    a.add_argument('--effort',type=int,default=5)
    a.add_argument('--sec',type=float,default=.16)
    a.add_argument('--threads',type=int,default=2)
    x=a.parse_args();attempt(x.tag,x.files,x.effort,x.sec,x.threads)
