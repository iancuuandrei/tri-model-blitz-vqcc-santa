"""Unmodified precompiled gcg, one independent process per hard puzzle.
Buffered puzzle/job inputs keep the worker free of unnecessary disk I/O.
Log the actual status per puzzle, including any timed out equal-state packing.
"""
from campaign import *
from concurrent.futures import ThreadPoolExecutor
def mem(name,blob):
    fd=os.memfd_create(name);os.write(fd,blob);os.lseek(fd,0,0)
    return fd
def project_header(i,pz):
    import io
    buf=io.StringIO();w=csv.writer(buf)
    w.writerow(['id','starting_values','targets','value_limit','registers'])
    s,t,L,n=pz[i];w.writerow([i,code(s),code(t),L,n])
    return buf.getvalue().encode()
def call(k,p,stage,sec,seed,timeout):
    payload=protocol(k,p,P,'gcg',sec,seed).encode()
    fd=mem("puzzle",project_header(k,P))
    cmd=[str(exe/'gcg'),'--cfg',str(cfg/(stage+'.cfg')),'--puzzles',f'/proc/self/fd/{fd}',
         '--best','/dev/null','--ref',str(len(p)),'--jobs','/dev/stdin','--threads','1',
         '--secs',str(sec),'--cyc',str(sec),'--repair','0.001','--rb','0.74','--out','/dev/stdout']
    t=time.monotonic()
    try:
        try:
            proc=subprocess.run(cmd,input=payload,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout,pass_fds=(fd,))
            txt=proc.stdout.decode();rc=proc.returncode
        except subprocess.TimeoutExpired as e:
            txt=(e.stdout or b'').decode();rc=124
    finally:
        os.close(fd)
    got=p;reported=False
    it=iter(txt.splitlines())
    for line in it:
        if line.startswith('R '):
            _,pid,old,n=line.split()
            assert pid==k and int(old)==len(p)
            a=[]
            for j in range(int(n)):
                op,x,y,d=next(it).split();a.append([op,int(x),int(y),int(d)])
            replay(P[k],a);reported=True
            if len(a)<len(p):got=a
        elif line.startswith('V '):reported=True
    if not reported and rc==0:rc=125
    return k,got,rc,round(time.monotonic()-t,4),txt
def run(src,ids,tag,stage,sec,seed,timeout,threads):
    assert 1<=threads<=3 and len(set(ids))==len(ids) and Path(tag).name==tag
    result=src.copy();cnt=Counter();t0=time.monotonic()
    def process(i):
        replay(P[i],src[i])
        return call(i,src[i],stage,sec,seed,timeout)
    with ThreadPoolExecutor(threads) as ex,open(tag+'.status','w') as f,open(tag+'.log','w')as log:
        for j,(k,p,rc,elapsed,txt) in enumerate(ex.map(process,ids),1):
            print(k,rc,len(src[k]),len(p),elapsed,file=f,flush=True)
            print(k,rc,txt,file=log)
            result[k]=p;cnt[rc]+=1
            if j%50==0:
                print(j,cnt,total(result),round(time.monotonic()-t0,1),flush=True)
    write(tag+'.csv',result)
    report=dict(count=len(ids),engine=stage,codes=cnt,elapsed=time.monotonic()-t0,before=total(src),after=total(result),wins=sum(len(result[i])<len(src[i])for i in ids),seconds=sec,threads=threads,seed=seed,timeout=timeout)
    print(report,flush=True);Path(tag+'.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('input');a.add_argument('tag')
    a.add_argument('--ids');a.add_argument('--min',type=int,default=160);a.add_argument('--max',type=int,default=4096)
    a.add_argument('--take',type=int)
    a.add_argument('--sec',type=float,default=.076)
    a.add_argument('--timeout',type=float,default=.52)
    a.add_argument('--seed',type=int,default=91582)
    a.add_argument('--threads',type=int,default=1);a.add_argument('--engine',default='anneal')
    x=a.parse_args();d=read(x.input)
    ids=Path(x.ids).read_text().split() if x.ids else sorted([k for k in P if x.min<=len(d[k])<=x.max],key=lambda k:len(d[k]))
    run(d,ids[:x.take],x.tag,x.engine,x.sec,x.seed,x.timeout,x.threads)
