"""All optimizer inputs are local derivations. No optimizer opens any public solution."""
import csv, json, os, time, sys, subprocess, hashlib, argparse
from pathlib import Path
from collections import Counter

if not __debug__:
    raise RuntimeError('Run without -O so validation checks remain active.')
here=Path(__file__).resolve().parent
os.chdir(here)
base=here.parents[1]
arena=base.parent/'00-alphaevolve-arena'
exe=arena/'sota_infra/bin'
cfg=arena/'research/sota_repos/zikuanqi-santa/vendor/slow_cooling'
inputs=base/'data/official/puzzles.csv'
wave=here.parent/'santa_neon_forensic_pt_lll/cleanroom_wave1.csv'
steiner=here.parent/'santa_neon_egraph_steiner/submission_egraph_steiner.csv'
os.environ.update(TMPDIR=str(here),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
def puzzles(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return {r['id']:(json.loads(r['starting_values']),json.loads(r['targets']),int(r['value_limit']),int(r['registers'])) for r in csv.DictReader(f)}
P=puzzles(inputs)
def code(program):
    return json.dumps(program,separators=(',',':'))
def digest(program):
    return hashlib.sha256(code(program).encode()).hexdigest()
def read(path):
    path=Path(path).resolve()
    if path.parent!=here and path not in (wave,steiner):
        raise PermissionError('Optimizer input must be local or one of the two supplied clean-room submissions.')
    result={}
    with open(path, newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            assert r['id'] not in result
            result[r['id']]=json.loads(r['program'])
    return result
def write(name,data):
    name=Path(name)
    assert name.resolve().parent==here
    with open(str(name)+'.new','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('id','program'))
        for k in sorted(data):w.writerow((k,code(data[k])))
    os.replace(str(name)+'.new',name)
def replay(header,p):
    starts,targets,L,n=header
    assert len(p)<=4096 and len(code(p))<=131072
    regs=starts+[None]*(n-len(starts)); seen=set(starts); ops=set(); seq=[]
    for op,a,b,d in p:
        assert all(type(i)==int and 0<=i<n for i in [a,b,d])
        x,y=regs[a],regs[b]; assert x and y
        if op=='+': z=x+y
        elif op=='-': z=x-y
        elif op=='*': z=x*y
        elif op=='/':
            z,r=divmod(x,y); assert r==0
        else: raise ValueError(op)
        assert 0<z<=L
        if op in '+*' and x>y:x,y=y,x
        ops.add((op,x,y,z))
        regs[d]=z; seen.add(z); seq.append(z)
    assert not set(targets)-seen
    return ops,seq
def total(d):
    return sum(map(len,d.values()))
def prepare():
    a,b=read(wave),read(steiner)
    assert set(a)==set(b)==set(P) and len(P)==1000
    assert total(a)==138692 and total(b)==138825
    for i in P:replay(P[i],a[i]); replay(P[i],b[i])
    d={i:min(a[i],b[i],key=len) for i in P}
    print('initial',total(a),total(b),'combined',total(d))
    write('start.csv',d)
    with open('instances.txt','w') as f:
        for i,(s,t,L,r) in P.items():
            print(i,L,r,len(s),len(t),*s,*t,file=f)
def records(filename):
    with open(filename) as lines:
        for line in lines:
            if not line.startswith('R '): continue
            _,k,old,n=line.split()[:4]
            p=[]
            for j in range(int(n)):
                op,x,y,d=next(lines).split()
                p.append([op,int(x),int(y),int(d)])
            yield k,int(old),p
def protocol(k,p,pz,engine,secs,seed):
    s,t,L,n=pz[k]
    if engine=='gcg': header=['J',k,secs,seed+int(k[-4:])*3571,len(p)]
    else: header=['P',k,len(s),*s,len(t),*t,L,n,len(p)]
    return ' '.join(map(str,header))+'\n'+''.join('%s %d %d %d\n'%tuple(item) for item in p)
def improve(name,src,stage,sec,threads=2,seed=220,which=None,pz=P,custom=None):
    assert 1<=threads<=3 and Path(name).name==name
    engine='gcg' if stage in ('anneal','reheat') else stage
    order=sorted(src,key=lambda k:-len(src[k])) if which is None else list(which)
    assert len(order)==len(set(order))
    t0=time.monotonic()
    files=[]; processes=[]; done=set()
    for part in range(1 if engine=='gcg' else threads):
        subset=order if engine=='gcg' else order[part::threads]
        if not subset:continue
        stem=f'{name}_{part}'; job=stem+'.jobs'; out=stem+'.out'
        with open(job,'w') as f:
            for k in subset:
                replay(pz[k],src[k])
                f.write(protocol(k,src[k],pz,engine,sec,seed))
        Path(out).write_text('')
        files.append(out)
        with open(stem+'.log','w') as log:
            if engine=='gcg':
                cmd=[exe/engine,'--jobs',job,'--puzzles',custom or inputs,'--best','start.csv','--threads',str(threads),'--cfg',cfg/(stage+'.cfg'),'--secs',str(sec),'--cyc',str(sec),'--repair',str(min(.08,sec*.13)),'--rb','0.68','--out',out]
                processes.append(subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT))
            else:
                cmd=[exe/engine,'--time',str(sec),'--seed',str(seed),'--T','0.22','--cap','2','--rb','0.82','--deep','0.38','--verbose']
                if engine=='hyperwalk' and name.startswith('fr'):cmd+=['--sched-tries','2','--sched-iters','7000']
                with open(job) as f,open(out,'w') as dest:
                    processes.append(subprocess.Popen(cmd,stdin=f,stdout=dest,stderr=log))
    codes=[proc.wait() for proc in processes]
    result=src.copy()
    stats=Counter()
    for path in files:
        for k,old,prog in records(path):
            assert k in src and old==len(src[k])
            done.add(k)
            if len(prog)<len(result[k]):
                try:replay(pz[k],prog)
                except (AssertionError,ValueError):
                    stats['invalid']+=1
                    continue
                stats['saved']+=len(result[k])-len(prog)
                stats['wins']+=1
                result[k]=prog
    write(name+'.csv',result)
    summary=dict(name=name,engine=stage,threads=threads,seconds_per_puzzle=sec,seed=seed,selected=len(order),returned_R=len(done),before=total(src),after=total(result),elapsed=round(time.monotonic()-t0,3),exit_codes=codes,**stats)
    print(summary,flush=True)
    Path(name+'.json').write_text(json.dumps(summary,indent=2))
    if any(codes): raise RuntimeError(codes)
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--prepare',action='store_true')
    a.add_argument('--input',default='start.csv')
    a.add_argument('--prefix',default='base')
    a.add_argument('--passes',default='')
    a.add_argument('--seed',type=int,default=2211)
    a.add_argument('--limit',type=int)
    a.add_argument('--threads',type=int,default=2)
    a.add_argument('--ids')
    a.add_argument('--pool',action='store_true')
    x=a.parse_args()
    if x.prepare:prepare()
    data=read(x.input)
    pz=puzzles('pool.csv') if x.pool else P
    order=Path(x.ids).read_text().split() if x.ids else sorted(data,key=lambda k:-len(data[k]))
    order=order[:x.limit]
    for j,p in enumerate(x.passes.split()):
        engine,budget=p.split('=')
        data=improve(x.prefix+str(j+1),data,engine,float(budget),x.threads,x.seed+3199*j,order,pz,'pool.csv' if x.pool else None)


